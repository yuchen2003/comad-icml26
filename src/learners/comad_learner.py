from ast import match_case
from functools import partial
import copy
from modules.mixers.lmix import LMixer, LMixerAttn
from modules.critics.comad import COMADCritic, StateEBM
import torch as th
import numpy as np
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import RMSprop, AdamW
from components.standarize_stream import RunningMeanStd
from utils.calc import compute_q_values
from utils.cont_utils import *
from controllers.transfer.tr_comad_controller import TrCOMADMAC
import pprint

class COMADLearner:
    # NOTE dicrete version, where q_critic and policy are with discrete action outputs
    def __init__(self, mac, logger, args):
        self.args = args
        # self.n_agents = args.n_agents
        self.mac: TrCOMADMAC = mac
        self.logger = logger

        assert self.args.stage1_steps <= self.args.cont_train_steps
        if self.args.abla_no_expand:
            setattr(self.args, "stage1_steps", self.args.cont_train_steps)
        
        self.stage1_steps = args.stage1_steps
        self.task2args = mac.task2args
        self.task2n_agents = mac.task2n_agents
        self.surrogate_decomposer = mac.surrogate_decomposer
        self.task2decomposer = mac.task2decomposer
        self.task2input_shape_info = mac.task2input_shape_info

        inputs = [self.task2input_shape_info, self.task2decomposer, self.task2n_agents, self.surrogate_decomposer, args]
        
        self.q_critic = COMADCritic(*inputs, is_v=False)
        self.v_critic = COMADCritic(*inputs, is_v=True)
        self.mixer = LMixerAttn(self.surrogate_decomposer, args)
        self.state_ebm = StateEBM(self.task2decomposer, args)
        
        agent_params, rho_params = mac.parameters()
        self.agent_params = list(agent_params)
        self.rho_params = list(rho_params)
        
        self.q_params = list(self.q_critic.parameters()) + list(self.mixer.parameters())
        self.v_params = list(self.v_critic.parameters())
        self.state_ebm_reg_params = list(self.state_ebm.parameters())
        
        match self.args.optim_type.lower():
            case "rmsprop":
                self.optimiser_func = partial(RMSprop, lr=self.args.lr, alpha=self.args.optim_alpha, eps=self.args.optim_eps, weight_decay=self.args.weight_decay)
            case "adam":
                self.optimiser_func = partial(AdamW, lr=self.args.lr, weight_decay=self.args.weight_decay)
            case _:
                raise ValueError("Invalid optimiser type", self.args.optim_type)
        self.agent_optimiser = self.optimiser_func(params=self.agent_params)
        self.rho_optimiser = self.optimiser_func(params=self.rho_params)
        self.q_optimiser = self.optimiser_func(params=self.q_params)
        self.v_optimiser = self.optimiser_func(params=self.v_params)
        self.state_ebm_optimiser = self.optimiser_func(params=self.state_ebm_reg_params)

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_q_critic = copy.deepcopy(self.q_critic)
        self.target_v_critic = copy.deepcopy(self.v_critic)
        self.target_mixer = copy.deepcopy(self.mixer)
        self.is_first_task = True
        self.is_expand_head = True
        self.use_latest_head = getattr(self.args, 'use_latest_head', True)
        
        self.log_stats_t = -self.args.learner_log_interval - 1
        self.training_steps = 0
        self.last_target_update_step = 0
        self.last_target_update_episode = 0
        
        self.task2train_info = {}
        for task, task_args in self.task2args.items():
            self.task2train_info[task] = {
                "log_stats_t": -task_args.learner_log_interval - 1,
                "log_stats_t2": -task_args.learner_log_interval - 1,
                "training_steps": 0
            }
        self.last_target_update_episode = 0
        self.total_training_steps = 0

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.task2ret_ms = {}
            for task in self.task2args.keys():
                self.task2ret_ms[task] = RunningMeanStd(shape=(self.task2n_agents[task], ), device=device)

        if self.args.standardise_rewards:
            self.task2rew_ms = {}
            self.task2aw_rew_ms_list = {}
            for task in self.task2args.keys():
                self.task2rew_ms[task] = RunningMeanStd(shape=(1, ), device=device)

        self.stage1_steps = 0
        self.stage2_steps = 0
        
        self.noise_func = direct_gaussian
        self.stage_switched = False
        self.ratio_clip_eps = args.ratio_clip_eps
        self.confidence_thres = args.confidence_thres
        
        # NOTE for ablation study
        self.rho_pos_records = {task: [] for task in self.task2args.keys()}
        self.rho_pri_records = {task: [] for task in self.task2args.keys()}

    # --------------------------- Stage control ---------------------------
    
    def _init_adaptor(self, task):
        adaptors = {
            "agent": self.mac.agent.policy_mh.init_adaptor(task),
            "rho": self.mac.agent.rho_mh.init_adaptor(task),
            "state_ebm": self.state_ebm.init_adaptor(task),
        }
        
        self.agent_adaptor_params = list(adaptors["agent"].parameters())
        self.rho_adaptor_params = list(adaptors["rho"].parameters())
        self.state_ebm_adaptor_params = list(adaptors["state_ebm"].parameters())
        
        self.agent_adaptor_optimizer = self.optimiser_func(params=self.agent_adaptor_params)
        self.rho_adaptor_optimizer = self.optimiser_func(params=self.rho_adaptor_params)
        self.state_ebm_adaptor_optimizer = self.optimiser_func(params=self.state_ebm_adaptor_params)
    
    def switch_adaptor(self, task):
        self.mac.agent.policy_mh.switch_adaptor(task)
        self.mac.agent.rho_mh.switch_adaptor(task)
        self.state_ebm.switch_adaptor(task)
    
    def check_need_alloc(self, test_batch, task, t_env):
        if self.is_first_task:
            self.is_expand_head = True
            return
        
        if self.args.abla_no_expand:
            self.is_expand_head = False
            return
        
        state = test_batch["state"][:, :-1]
        terminated = test_batch["terminated"][:, :-1].float()
        mask = test_batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        all_s_ratio = self.state_ebm.all_forward(state, task).squeeze(-2)
        # [bs, T, n_head]; mean over T, max over heads, mean over batch
        mask = mask.expand_as(all_s_ratio)
        s_ratio_mean = (all_s_ratio * mask).sum(1) / mask.sum(1)
        if s_ratio_mean.max(-1)[0].mean() > self.confidence_thres: # NOTE absolute criterion
            self.is_expand_head = False
            target_head_idx = s_ratio_mean.mean(0).max(-1)[1]
            self.target_state_ebm_head =  list(set(self.state_ebm.task2adaptors.values()))[target_head_idx]
            self.target_policy_head =  list(set(self.mac.agent.policy_mh.task2adaptors.values()))[target_head_idx]
            self.target_rho_head =  list(set(self.mac.agent.rho_mh.task2adaptors.values()))[target_head_idx]
        else:
            self.is_expand_head = True
            print("===== Need Allocation") 
        
        self.logger.log_stat("stat/s_ratio_max_mean_alloc", s_ratio_mean.max(-1)[0].mean().item(), t_env)
        self.logger.log_stat("stat/s_ratio_batch_max_alloc", s_ratio_mean.max().item(), t_env)
        
        if self.args.force_expand:
            self.is_expand_head = True
            return
        
    def target_head_switch(self):
        self.mac.agent.policy_mh.cur_adaptor = self.target_policy_head
        self.mac.agent.rho_mh.cur_adaptor = self.target_rho_head
        self.state_ebm.cur_adaptor = self.target_state_ebm_head
    
    def preset(self, task):
        print("===== Preset task (init adaptor, switch adaptor): ", task)
        if self.use_latest_head:
            if self.is_expand_head:
                print("************** Expand")
                self._init_adaptor(task)
            self.switch_adaptor(task)
        else:
            assert 0
            if self.is_expand_head:
                print("************** Expand")
                self._init_adaptor(task)
                self.switch_adaptor(task)
            else:
                self.target_head_switch()
    
    def postset(self, task):
        print("===== Postset task (reset l2, reinit modules): ", task)
        if self.is_first_task:
            self.is_first_task = False
            self._reset_l2()
            
        self._reinit()
    
    def _reset_l2(self):
        print("===== Reset l2")
        self.state_ebm_rec = []
        self.state_ebm_reg_params = list(self.state_ebm.state_enc.parameters())
        for p in self.state_ebm_reg_params:
            self.state_ebm_rec.append(p.clone().detach().cuda())
        
        self.agent_enc_rec = []
        self.agent_enc_params = list(self.mac.agent.enc.parameters())
        for p in self.agent_enc_params:
            self.agent_enc_rec.append(p.clone().detach().cuda())
        
    def _reinit(self):
        l2_init_norm_control(self.q_critic)
        l2_init_norm_control(self.v_critic)
        l2_init_norm_control(self.mixer)
        l2_init_norm_control(self.target_q_critic)
        l2_init_norm_control(self.target_v_critic)
        l2_init_norm_control(self.target_mixer)
        
    def _stage_switch(self):
        print("===== Stage switch")
        copy_params_recursive(self.mac.agent.off_dec, self.mac.agent.policy_mh.cur_adaptor)

    # --------------------------- Training ---------------------------
    
    def train(self, batch, t_env: int, episode_num: int, task: str):
        # test ebm # NOTE only for testing EBM
        # self.train_ebm(batch, t_env, episode_num, task)
        # return
        
        # test actor
        if self.is_first_task or len(self.mac.agent.policy_mh.cur_all_task) == 1:
            self.train_stage1(batch, self.stage1_steps, episode_num, task, train_stage=0)
            self.stage1_steps += 1
        else:
            if t_env % self.args.cont_train_steps < self.args.stage1_steps:
                if self.stage_switched:
                    self.stage_switched = False

                self.train_stage1(batch, self.stage1_steps, episode_num, task, train_stage=1)
                self.stage1_steps += 1
            else:
                if not self.stage_switched:
                    self.stage_switched = True
                    self._stage_switch()
        
                self.train_stage2(batch, self.stage2_steps, episode_num, task)
                self.stage2_steps += 1
        
    def train_stage1(self, batch, t_env: int, episode_num: int, task: str, train_stage=0):
        # Get the relevant quantities
        state = batch["state"][:, :-1]
        action_onehot = batch["actions_onehot"][:, :-1]
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        # terminated point 1 -> 0
        avail_actions = batch["avail_actions"]
        
        obs_inputs = self._build_inputs(batch, task)
        
        cur_q_vals = self.q_critic(obs_inputs[:, :-1], task)
        cur_chosen_q_vals = th.gather(cur_q_vals, dim=3, index=actions).squeeze(-1)
        cur_chosen_q_tot = self.mixer(cur_chosen_q_vals, batch["state"][:, :-1], self.task2decomposer[task])
        
        next_v_vals = self.target_v_critic(obs_inputs[:, 1:], task).squeeze(-1) # (b, T, n_agents, 1)
        target_w, target_b = self.target_mixer.w_and_b(batch["state"], self.task2decomposer[task]) # (b, T, n_agents, 1). (b, T, 1)
        next_w, next_b = target_w[:, 1:], target_b[:, 1:]
        next_v_tot = (next_w * next_v_vals).sum(dim=-1, keepdim=True) + next_b
        
        q_target = rewards + self.args.gamma * (1 - terminated) * next_v_tot.detach()
        q_error = (cur_chosen_q_tot - q_target) # (bs, T, 1) 
        
        mask_q = mask.expand_as(q_error)
        
        q_loss = ((q_error * mask_q) ** 2).sum() / mask_q.sum() # 1 Q loss
        
        target_q_vals = self.target_q_critic(obs_inputs[:, :-1], task)
        targe_chosen_q_vals = th.gather(target_q_vals, dim=3, index=actions).squeeze(-1)
        target_w = target_w[:, :-1]
        cur_v = self.v_critic(obs_inputs[:, :-1], task).squeeze(-1) # (b, T, n_agents)
        
        z = 1 / self.args.alpha_temp * (target_w.detach() * targe_chosen_q_vals.detach() - target_w.detach() * cur_v) 
        z = th.clamp(z, min=-10.0, max=10.0)
        max_z = th.max(z)
        max_z = th.where(max_z < -1.0, th.tensor(-1.0).to(self.args.device), max_z)
        max_z = max_z.detach()
        
        v_error = th.exp(z - max_z) + th.exp(-max_z) * target_w.detach() * cur_v / self.args.alpha_temp
        mask_v = mask_q.expand_as(v_error)
        
        v_loss = (v_error * mask_v).sum() / mask_v.sum() # V loss

        exp_a = th.exp(z).detach()
        
        T = batch.max_seq_length - 1
        mac_out = [None] * T
        rho_infer_list = [None] * T
        
        self.mac.init_hidden(batch.batch_size, task)
        rho_pos = self.mac.rho.forward(obs_inputs[:, :-1], mask, state, action_onehot, task)
        
        for t in range(T):
            agent_out, old_agent_out, off_agent_out, rho_infer = self.mac.forward(
                batch, rho_pos[:, t], t, task, train_stage=train_stage
            )
            mac_out[t] = agent_out
            rho_infer_list[t] = rho_infer

        mac_out = th.stack(mac_out, dim=1)
        rho_infer_list = th.stack(rho_infer_list, dim=1)
        
        # NOTE
        if self.args.abla_z:
            self.rho_pos_records[task].append(rho_pos.detach().cpu().numpy())
            self.rho_pri_records[task].append(rho_infer_list.detach().cpu().numpy())
            
            return
        
        mac_out = mac_out.clone()
        mac_out[avail_actions[:, :-1]==0] = 1e-10
        
        dist = Categorical(probs=mac_out)
        
        log_probs = dist.log_prob(actions.squeeze(-1)) # (bs, T, n_agents)
        mask_a = mask_q.expand_as(log_probs)
        
        actor_loss = -((exp_a * log_probs) * mask_a).sum() / mask_a.sum() # 3 AWR loss
        
        states = batch["state"][:, :-1]
        states_in = states
        
        noised_states = self.noise_func(states, self.args.ebm_noise_scale)
        noised_states_in = noised_states
        s_ratio = self.state_ebm.forward(states_in, task)
        noised_s_ratio = self.state_ebm.forward(noised_states_in, task)
        
        log_prob_real = F.logsigmoid(s_ratio)
        log_prob_noise = F.logsigmoid(-noised_s_ratio)
        
        state_ebm_loss = -((log_prob_real + log_prob_noise) * mask).sum() / mask.sum() # 4 NCE loss
        
        if not self.is_first_task: # 5 L2 Loss
            state_ebm_l2_loss = get_l2_loss(self.state_ebm_reg_params, self.state_ebm_rec)
            state_ebm_loss = state_ebm_loss + self.args.l2_lambda * state_ebm_l2_loss
        
            agent_enc_l2_loss = get_l2_loss(self.agent_enc_params, self.agent_enc_rec)
            actor_loss = actor_loss + self.args.l2_lambda * agent_enc_l2_loss
        else:
            state_ebm_l2_loss = th.tensor(0., device=self.args.device)
            agent_enc_l2_loss = th.tensor(0., device=self.args.device)
        
        grad_norm = 0 # not correct for calculating the total norm, but just reflect if gradient explodes
        
        mask_rho = mask.unsqueeze(-1)
        rho_q_probs = F.softmax(rho_pos, dim=-1)
        rho_log_q = F.log_softmax(rho_pos, dim=-1)
        rho_log_p = F.log_softmax(rho_infer_list, dim=-1)
        rho_loss = ((rho_q_probs.detach() * (rho_log_q.detach() - rho_log_p)) * mask_rho).sum() / mask_rho.sum() # 6 KL Loss
        actor_loss = actor_loss + self.args.rho_lambda * rho_loss
        
        self.agent_optimiser.zero_grad()              # Cont agent|Rho enc
        self.rho_optimiser.zero_grad()                # Rho posterior
        self.agent_adaptor_optimizer.zero_grad()      # Cont agent MH
        self.rho_adaptor_optimizer.zero_grad()        # Rho prior MH
        actor_loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.agent_params + self.agent_adaptor_params + self.rho_params + self.rho_adaptor_params, 2 * self.args.grad_norm_clip)
        self.agent_optimiser.step()
        self.rho_optimiser.step()
        self.agent_adaptor_optimizer.step()
        self.rho_adaptor_optimizer.step()
        
        self.q_optimiser.zero_grad()
        q_loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.q_params, self.args.grad_norm_clip)
        self.q_optimiser.step()
        
        self.v_optimiser.zero_grad()
        v_loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.v_params, self.args.grad_norm_clip)
        self.v_optimiser.step()
        
        self.state_ebm_optimiser.zero_grad()
        self.state_ebm_adaptor_optimizer.zero_grad()
        state_ebm_loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.state_ebm_reg_params + self.state_ebm_adaptor_params, self.args.grad_norm_clip)
        self.state_ebm_optimiser.step()
        self.state_ebm_adaptor_optimizer.step()
        
        if self.args.target_update_interval_or_tau > 1 and (episode_num - self.last_target_update_episode) / self.args.target_update_interval_or_tau >= 1.0:
            self._update_targets_hard()
            self.last_target_update_episode = episode_num
        elif self.args.target_update_interval_or_tau <= 1.0:
            self._update_targets_soft(self.args.target_update_interval_or_tau)
        
        if t_env - self.task2train_info[task]["log_stats_t"] >= self.args.learner_log_interval:
            self.logger.log_stat("loss/q_loss", q_loss.item(), t_env)
            self.logger.log_stat("loss/v_loss", v_loss.item(), t_env)
            self.logger.log_stat("loss/actor_loss", actor_loss.item(), t_env)
            self.logger.log_stat("loss/rho_loss-stage1", rho_loss.item(), t_env)
            self.logger.log_stat("loss/state_ebm_loss", state_ebm_loss.mean().item(), t_env)
            self.logger.log_stat("stat/grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat("stat/Q_mean", cur_chosen_q_tot.mean().item(), t_env)
            self.logger.log_stat("stat/V_mean", cur_v.mean().item(), t_env)
            self.logger.log_stat("stat/Adv_mean", z.mean().item(), t_env)
            
            if not self.is_first_task:
                all_s_ratio = self.state_ebm.all_forward(state, task).squeeze(-2)
                # [bs, T, n_head]; mean over T, max over heads, mean over batch
                mask_ratio = mask.expand_as(all_s_ratio)
                s_ratio_mean = (all_s_ratio * mask_ratio).sum(1) / mask_ratio.sum(1)
                self.logger.log_stat("stat/s_ratio_max_mean", s_ratio_mean.max(-1)[0].mean().item(), t_env)
                self.logger.log_stat("stat/s_ratio_batch_max", s_ratio_mean.max().item(), t_env)
            
            true_q = (compute_q_values(rewards, self.args.gamma) * mask).sum().item() / mask.sum().item()
            self.logger.log_stat(f"stat/true_Q", true_q, t_env)
            
            self.task2train_info[task]["log_stats_t"] = t_env

    def train_stage2(self, batch, t_env: int, episode_num: int, task: str):
        # Get the relevant quantities
        state = batch["state"][:, :-1]
        actions = batch["actions"][:, :-1]
        rewards = batch["reward"][:, :-1]
        action_onehot = batch["actions_onehot"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        
        full_mask = batch["filled"].float() * (1 - batch["terminated"].float())
        full_mask = full_mask.repeat(self.task2n_agents[task], 1, 1)
        # terminated point 1 -> 0
        avail_actions = batch["avail_actions"]
        
        bs = batch.batch_size
        T = batch.max_seq_length - 1
        n = self.task2n_agents[task]
        obs_inputs = self._build_inputs(batch, task)
        
        cur_q_vals = self.q_critic(obs_inputs[:, :-1], task)
        cur_chosen_q_vals = th.gather(cur_q_vals, dim=3, index=actions).squeeze(-1)
        cur_chosen_q_tot = self.mixer(cur_chosen_q_vals, batch["state"][:, :-1], self.task2decomposer[task])
        
        next_v_vals = self.target_v_critic(obs_inputs[:, 1:], task).squeeze(-1) # (b, T, n_agents, 1)
        target_w, target_b = self.target_mixer.w_and_b(batch["state"], self.task2decomposer[task]) # (b, T, n_agents, 1). (b, T, 1)
        next_w, next_b = target_w[:, 1:], target_b[:, 1:]
        next_v_tot = (next_w * next_v_vals).sum(dim=-1, keepdim=True) + next_b
        
        q_target = rewards + self.args.gamma * (1 - terminated) * next_v_tot.detach()
        q_error = (cur_chosen_q_tot - q_target) # (bs, T, 1) 
        
        mask_q = mask.expand_as(q_error)
        
        q_loss = ((q_error * mask_q) ** 2).sum() / mask_q.sum() # 1 Q loss
        
        target_q_vals = self.target_q_critic(obs_inputs[:, :-1], task)
        targe_chosen_q_vals = th.gather(target_q_vals, dim=3, index=actions).squeeze(-1)
        target_w = target_w[:, :-1]
        cur_v = self.v_critic(obs_inputs[:, :-1], task).squeeze(-1) # (b, T, n_agents)
        
        z = 1 / self.args.alpha_temp * (target_w.detach() * targe_chosen_q_vals.detach() - target_w.detach() * cur_v) 
        z = th.clamp(z, min=-10.0, max=10.0)
        max_z = th.max(z)
        max_z = th.where(max_z < -1.0, th.tensor(-1.0).to(self.args.device), max_z)
        max_z = max_z.detach()
        
        v_error = th.exp(z - max_z) + th.exp(-max_z) * target_w.detach() * cur_v / self.args.alpha_temp
        mask_v = mask_q.expand_as(v_error)
        
        v_loss = (v_error * mask_v).sum() / mask_v.sum() # 2 V loss
        
        mac_out, mac_out_old, mac_out_off, rho_infer_list = [], [], [], []
        self.mac.init_hidden(batch.batch_size, task)
        rho_pos = self.mac.rho.forward(obs_inputs[:, :-1], mask, state, action_onehot, task)
        for t in range(batch.max_seq_length - 1):
            agent_out, old_agent_outs, off_agent_out, rho_infer = self.mac.forward(batch, rho_pos[:, t], t, task, train_stage=2)
            mac_out.append(agent_out)
            mac_out_old.append(old_agent_outs)
            mac_out_off.append(off_agent_out)
            rho_infer_list.append(rho_infer)
        
        mac_out = th.stack(mac_out, dim=1)
        rho_infer_list = th.stack(rho_infer_list, dim=1)
        mac_out[avail_actions[:, :-1]==0] = 1e-10
        dist = Categorical(probs=mac_out)
        
        with th.no_grad():
            mac_out_off = th.stack(mac_out_off, dim=1)
            mac_out_off[avail_actions[:, :-1]==0] = 1e-10
            off_log_prob = mac_out_off.log().gather(-1, actions).squeeze(-1)
            
            mac_out_old = th.stack(mac_out_old, dim=2).detach().permute(1, 2, 0, 3, 4)
            expand_avail_actions = avail_actions[:, :-1].unsqueeze(2).expand_as(mac_out_old)
            mac_out_old[expand_avail_actions==0] = 1e-10
            old_dist = Categorical(probs=mac_out_old)
            
            n_cur_head = len(self.mac.agent.policy_mh.cur_all_task) - 1 # number of reusable heads
            n_reuse_head = min(self.args.n_reuse_heads, n_cur_head)
            
            all_s_ratio = self.state_ebm.all_forward(state, task).squeeze(-2)
            if self.args.abla_no_delta:
                all_s_ratio = th.ones_like(all_s_ratio)
            # delta_m_all = th.softmax(all_s_ratio, dim=-1)
            delta_m_all = F.normalize(all_s_ratio, p=1, dim=-1)
            delta_m_m = delta_m_all[..., -1].view(bs, T, 1)
            # delta_m_1_all = th.softmax(all_s_ratio[..., :-1], dim=-1) # (bs, T, n_cur_head)
            delta_m_1_all = F.normalize(all_s_ratio[..., :-1], p=1, dim=-1) # (bs, T, n_cur_head)
            delta_m_1_chosen = delta_m_1_all.view(bs, T, n_reuse_head, 1, 1)
            old_logits = (old_dist.logits * delta_m_1_chosen).sum(2)
            old_log_prob = F.log_softmax(old_logits, dim=-1).gather(-1, actions).squeeze(-1)

            # Delta Thresholding
            delta_m_m = th.where(delta_m_m > self.args.delta_m_thres, th.ones_like(delta_m_m), delta_m_m)
            # delta_m_m = th.ones_like(delta_m_m)
            
            exp_weight = th.exp(z + delta_m_m * off_log_prob + (1 - delta_m_m) * old_log_prob)

        # NOTE 
        if self.args.abla_z:
            self.rho_pos_records[task].append(rho_pos.detach().cpu().numpy())
            self.rho_pri_records[task].append(rho_infer_list[-1].detach().cpu().numpy())
            
            return
        
        log_probs = dist.log_prob(actions.squeeze(-1))
        pi_loss = -((exp_weight * log_probs) * mask).sum() / mask.sum() # 3 π loss
        cont_agent_l2_loss = get_l2_loss(self.agent_enc_params, self.agent_enc_rec) # 4 L2 loss
        loss = pi_loss + self.args.l2_lambda * cont_agent_l2_loss
        
        mask_rho = mask.unsqueeze(-1)
        rho_q_probs = F.softmax(rho_pos, dim=-1)
        rho_log_q = F.log_softmax(rho_pos, dim=-1)
        rho_log_p = F.log_softmax(rho_infer_list, dim=-1)
        rho_loss = ((rho_q_probs.detach() * (rho_log_q.detach() - rho_log_p)) * mask_rho).sum() / mask_rho.sum() # 5 KL loss
        loss = loss + self.args.rho_lambda * rho_loss
        
        grad_norm = 0
        
        self.agent_optimiser.zero_grad()
        self.rho_optimiser.zero_grad()
        self.agent_adaptor_optimizer.zero_grad()
        self.rho_adaptor_optimizer.zero_grad()
        
        loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.agent_params + self.agent_adaptor_params + self.rho_params + self.rho_adaptor_params, 2 * self.args.grad_norm_clip)
        
        self.agent_optimiser.step()
        self.rho_optimiser.step()
        self.agent_adaptor_optimizer.step()
        self.rho_adaptor_optimizer.step()
        
        self.q_optimiser.zero_grad()
        q_loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.q_params, self.args.grad_norm_clip)
        self.q_optimiser.step()
        
        self.v_optimiser.zero_grad()
        v_loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.v_params, self.args.grad_norm_clip)
        self.v_optimiser.step()
        
        if self.args.target_update_interval_or_tau > 1 and (episode_num - self.last_target_update_episode) / self.args.target_update_interval_or_tau >= 1.0:
            self._update_targets_hard()
            self.last_target_update_episode = episode_num
        elif self.args.target_update_interval_or_tau <= 1.0:
            self._update_targets_soft(self.args.target_update_interval_or_tau)
        
        if t_env - self.task2train_info[task]["log_stats_t2"] >= self.args.learner_log_interval:
            self.logger.log_stat("loss/cont_loss", pi_loss.item(), t_env)
            self.logger.log_stat("loss/rho_loss-stage2", rho_loss.item(), t_env)
            if not self.is_first_task:
                self.logger.log_stat("stat/delta_m_m_mean", delta_m_m.mean().item(), t_env)
                self.logger.log_stat("stat/delta_m_m_std", delta_m_m.std().item(), t_env)
                
            self.logger.log_stat("loss/q_loss-stage2", q_loss.item(), t_env)
            self.logger.log_stat("loss/v_loss-stage2", v_loss.item(), t_env)
            self.logger.log_stat("stat/grad_norm-stage2", grad_norm.item(), t_env)
            self.logger.log_stat("stat/Q_mean-stage2", cur_chosen_q_tot.mean().item(), t_env)
            self.logger.log_stat("stat/V_mean-stage2", cur_v.mean().item(), t_env)
            self.logger.log_stat("stat/Adv_mean-stage2", z.mean().item(), t_env)
            
            if not self.is_first_task:
                all_s_ratio = self.state_ebm.all_forward(state, task).squeeze(-2)
                # [bs, T, n_head]; mean over T, max over heads, mean over batch
                mask_ratio = mask.expand_as(all_s_ratio)
                s_ratio_mean = (all_s_ratio * mask_ratio).sum(1) / mask_ratio.sum(1)
                self.logger.log_stat("stat/s_ratio_max_mean", s_ratio_mean.max(-1)[0].mean().item(), t_env)
                self.logger.log_stat("stat/s_ratio_batch_max", s_ratio_mean.max().item(), t_env)
            
            true_q = (compute_q_values(rewards, self.args.gamma) * mask).sum().item() / mask.sum().item()
            self.logger.log_stat(f"stat/true_Q-stage2", true_q, t_env)
            
            self.task2train_info[task]["log_stats_t2"] = t_env
    
    def train_ebm(self, batch, t_env: int, episode_num: int, task: str):
        # Get the relevant quantities
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        states = batch["state"][:, :-1]
        states_in = states
        
        noised_states = self.noise_func(states, self.args.ebm_noise_scale)
        noised_states_in = noised_states
        s_ratio = self.state_ebm(states_in, task)
        noised_s_ratio = self.state_ebm(noised_states_in, task)
        
        log_prob_real = F.logsigmoid(s_ratio)
        log_prob_noise = F.logsigmoid(-noised_s_ratio)
        
        state_ebm_loss = -((log_prob_real + log_prob_noise) * mask).sum() / mask.sum() # NOTE 4 Energy NLL loss
        
        if not self.is_first_task:
            state_ebm_l2_loss = get_l2_loss(self.state_ebm_reg_params, self.state_ebm_rec)
            state_ebm_loss = state_ebm_loss + self.args.l2_lambda * state_ebm_l2_loss
        else:
            state_ebm_l2_loss = th.tensor(0., device=self.args.device)
        
        grad_norm = 0 # not correct for calculating the total norm, but just reflect if gradient explodes
        
        self.state_ebm_optimiser.zero_grad()
        self.state_ebm_adaptor_optimizer.zero_grad()
        state_ebm_loss.backward()
        grad_norm += th.nn.utils.clip_grad_norm_(self.state_ebm_reg_params + self.state_ebm_adaptor_params, self.args.grad_norm_clip)
        self.state_ebm_optimiser.step()
        self.state_ebm_adaptor_optimizer.step()
        
        if self.args.target_update_interval_or_tau > 1 and (episode_num - self.last_target_update_episode) / self.args.target_update_interval_or_tau >= 1.0:
            self._update_targets_hard()
            self.last_target_update_episode = episode_num
        elif self.args.target_update_interval_or_tau <= 1.0:
            self._update_targets_soft(self.args.target_update_interval_or_tau)
        
        if t_env - self.task2train_info[task]["log_stats_t"] >= self.args.learner_log_interval:
            self.logger.log_stat("loss/state_ebm_loss", state_ebm_loss.mean().item(), t_env)
            self.logger.log_stat("loss/state_ebm_l2_loss", state_ebm_l2_loss.item(), t_env)
            self.logger.log_stat("stat/grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat("stat/state_energy_mean", s_ratio.mean().item(), t_env)
            # self.logger.log_stat("stat/state_energy_std", s_ratio.std().item(), t_env)
            
            self.task2train_info[task]["log_stats_t"] = t_env
    
    def val_ebm(self, batch, t_env: int, episode_num: int, task: str): 
        # Get the relevant quantities
        with th.no_grad():
            states = batch["state"][:, :-1]
            terminated = batch["terminated"][:, :-1].float()
            mask = batch["filled"][:, :-1].float()
            mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
            bs = batch.batch_size
            T = batch.max_seq_length - 1

            states_in = states
            noised_states = self.noise_func(states, self.args.ebm_noise_scale)
            noised_states_in = noised_states
            s_ratio = self.state_ebm(states_in, task)
            noised_s_ratio = self.state_ebm(noised_states_in, task)
            
            log_prob_real = F.logsigmoid(s_ratio)
            log_prob_noise = F.logsigmoid(-noised_s_ratio)
            
            state_ebm_loss = -((log_prob_real + log_prob_noise) * mask).sum() / mask.sum()
            
            all_s_ratio = self.state_ebm.all_forward(states, task).squeeze(-2)
            # delta_m_all = th.softmax(all_s_ratio, dim=-1)
            delta_m_all = F.normalize(all_s_ratio, p=1, dim=-1)
            delta_m_m = delta_m_all[..., -1].view(bs, T, 1)
    
        self.logger.log_stat(f"{task}/state_ebm_loss_val", state_ebm_loss.item(), t_env)
        energy_mean = (s_ratio * mask).sum() / mask.sum()
        self.logger.log_stat(f"{task}/state_energy_val", energy_mean.item(), t_env)
        delta_mean = (delta_m_m * mask).sum() / mask.sum()
        self.logger.log_stat(f"{task}/delta_m_m_val", delta_mean.item(), t_env)
    
    def _build_inputs(self, batch, task):
        inputs  = []
        bs, max_t = batch.batch_size, batch.max_seq_length
        n_agents = self.task2n_agents[task]
        inputs.append(batch["obs"])
        assert batch.max_seq_length == batch["state"].shape[1]
        if self.args.obs_last_action:
            inputs.append(th.cat([th.zeros_like(batch["actions_onehot"][:, :1]), batch["actions_onehot"][:, :-1]], dim=1))
        if self.args.obs_agent_id:
            inputs.append(th.eye(n_agents).unsqueeze(0).unsqueeze(0).expand(bs, max_t, -1, -1).to(self.args.device))
        inputs = th.cat([x.reshape(bs, max_t, n_agents, -1) for x in inputs], dim=-1)
        return inputs
    
    def _update_targets_hard(self):
        self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.target_q_critic.load_state_dict(self.q_critic.state_dict())
        self.target_v_critic.load_state_dict(self.v_critic.state_dict())
        
    def _update_targets_soft(self, tau):
        for target_param, param in zip(self.target_mixer.parameters(), self.mixer.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)
            
        for target_param, param in zip(self.target_q_critic.parameters(), self.q_critic.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)
        
        for target_param, param in zip(self.target_v_critic.parameters(), self.v_critic.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)
        
    def cuda(self):
        self.mac.cuda()
        self.state_ebm.cuda()
        self.q_critic.cuda()
        self.target_q_critic.cuda()
        self.v_critic.cuda()
        self.target_v_critic.cuda()
        self.mixer.cuda()
        self.target_mixer.cuda()
    
    def save_models(self, path):
        self.mac.save_models(path)
        th.save(self.q_critic.state_dict(), "{}/q_critic.th".format(path))  
        th.save(self.v_critic.state_dict(), "{}/v_critic.th".format(path))
        th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        # th.save(self.state_ebm.state_dict(), "{}/state_ebm.th".format(path))
        
        th.save(self.agent_optimiser.state_dict(), "{}/agent_opt.th".format(path))
        th.save(self.q_optimiser.state_dict(), "{}/q_opt.th".format(path))
        th.save(self.v_optimiser.state_dict(), "{}/v_opt.th".format(path))
        th.save(self.state_ebm_optimiser.state_dict(), "{}/state_ebm_opt.th".format(path))
    
    def load_models(self, path):
        self.mac.load_models(path)
        self.mixer.load_state_dict(th.load("{}/mixer.th".format(path)))
        self.target_mixer.load_state_dict(th.load("{}/mixer.th".format(path)))
        self.q_critic.load_state_dict(th.load("{}/q_critic.th".format(path)))
        self.target_q_critic.load_state_dict(th.load("{}/q_critic.th".format(path)))
        self.v_critic.load_state_dict(th.load("{}/v_critic.th".format(path)))
        self.target_v_critic.load_state_dict(th.load("{}/v_critic.th".format(path)))
        # self.state_ebm.load_state_dict(th.load("{}/state_ebm.th".format(path)))
        
        self.agent_optimiser.load_state_dict(th.load("{}/agent_opt.th".format(path)))
        self.q_optimiser.load_state_dict(th.load("{}/q_opt.th".format(path)))
        self.v_optimiser.load_state_dict(th.load("{}/v_opt.th".format(path)))
        self.state_ebm_optimiser.load_state_dict(th.load("{}/state_ebm_opt.th".format(path)))
    