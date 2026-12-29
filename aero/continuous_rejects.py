import numpy as np
from abc import ABC, abstractmethod

class BasicBandit(ABC):

    def __init__(self, num_arms) -> None:
        self.num_arms = num_arms
    
    @abstractmethod
    def update(self, play, reward):
        pass
    
    @abstractmethod
    def choose_action(self):
        pass

    @abstractmethod
    def best_arm(self):
        pass

    @abstractmethod
    def reset(self):
        pass

class ContinuousRejects(BasicBandit):

    def __init__(self, num_arms: int = 0, T: int = 0, target_arms: int = 1) -> None:
        super().__init__(num_arms)
        self.T = T
        self.L = np.ceil(np.log2(self.num_arms))
        self.target_arms = target_arms
        self.active_arms = np.arange(self.num_arms)
        self.non_active_arms = np.array([], dtype=int)
        self.num_active_arms = len(self.active_arms)
        self.num_pulls = np.zeros(self.num_active_arms, dtype=float)
        self.sample_mean = np.zeros(self.num_active_arms, dtype=float)
        self.cumulative_rewards = np.zeros(num_arms, dtype=float)

        # weighted modes: running second-moment statistics
        self.reward_square_sums = np.zeros(num_arms, dtype=float)

        # weighted modes: finalized per-arm evidence saved at rejection time
        self.final_num_pulls = np.zeros(num_arms, dtype=float)          # N_i
        self.final_active_size = np.ones(num_arms, dtype=float)         # j_i
        self.final_effective_budget = np.full(num_arms, max(float(T), 1.0), dtype=float)  # B_i
        self.final_var_hat = np.zeros(num_arms, dtype=float)            # v_hat_i
        self.weight_info_finalized = np.zeros(num_arms, dtype=bool)

        # theta = 1/self.__log_bar(self.num_arms)
        theta = 0.0
        self.threshold = np.ceil(theta * T)

        self.t = 0

    def __log_bar(self, m: int = 30):

        temp_bar = [1 / i for i in range(2, m + 1)]
        return 1 / 2 + sum(temp_bar)

    def __current_effective_budget(self, eps: float = 1e-12):
        rejected_pulls = sum([self.num_pulls[int(i)] for i in self.non_active_arms])
        return max(float(self.T - rejected_pulls), eps)

    def __empirical_var_hat(self, arm: int):
        N_i = self.num_pulls[arm]
        if N_i <= 0:
            return 0.0
        mean_i = self.sample_mean[arm]
        second_moment = self.reward_square_sums[arm] / float(N_i)
        var_hat_i = second_moment - mean_i * mean_i
        return max(float(var_hat_i), 0.0)

    def __save_weight_info(self, arm: int, eps: float = 1e-12):
        self.final_num_pulls[arm] = self.num_pulls[arm]
        self.final_active_size[arm] = self.num_active_arms
        self.final_effective_budget[arm] = self.__current_effective_budget(eps)
        self.final_var_hat[arm] = self.__empirical_var_hat(arm)
        self.weight_info_finalized[arm] = True

    def finalize_remaining_weight_info(self, eps: float = 1e-12):
        for arm in range(self.num_arms):
            if (not self.weight_info_finalized[arm]) and (self.num_pulls[arm] > 0):
                self.__save_weight_info(arm, eps)

    def get_weights(
        self,
        mode: str = "unweighted",
        alpha: float = 1.0,
        w_min: float = 0.3,
        w_max: float = 3.0,
        eps: float = 1e-6,
        delta: float = 0.05,
        reward_min: float = 0.0,
        reward_max: float = 1.0,
    ):
        self.finalize_remaining_weight_info(eps)

        weights = np.zeros(self.num_arms, dtype=float)
        valid = self.final_num_pulls > 0
        if not np.any(valid):
            return weights

        mode = mode.lower()
        K = np.sum(valid)

        if mode in ["unweighted", "appo", "none"]:
            weights[valid] = 1.0
            return weights

        if mode in ["beta", "beta_based", "beta-based"]:
            beta = np.zeros(self.num_arms, dtype=float)
            beta[valid] = (
                self.final_num_pulls[valid]
                * np.array([self.__log_bar(int(max(self.final_active_size[i], 1))) for i in range(self.num_arms)])[valid]
                / np.maximum(self.final_effective_budget[valid], eps)
            )
            beta_bar = np.mean(beta[valid])
            raw = np.zeros(self.num_arms, dtype=float)
            raw[valid] = (beta[valid] / max(beta_bar, eps)) ** alpha

        elif mode in ["se", "se_based", "se-based"]:
            se = np.zeros(self.num_arms, dtype=float)
            se[valid] = np.sqrt(self.final_var_hat[valid] / np.maximum(self.final_num_pulls[valid], eps))
            inv_se = np.zeros(self.num_arms, dtype=float)
            inv_se[valid] = 1.0 / (se[valid] + eps)
            inv_se_bar = np.mean(inv_se[valid])
            raw = np.zeros(self.num_arms, dtype=float)
            raw[valid] = (inv_se[valid] / max(inv_se_bar, eps)) ** alpha

        elif mode in ["hoeffding", "hoeffding_based", "hoeffding-based"]:
            reward_range = reward_max - reward_min
            h = np.zeros(self.num_arms, dtype=float)
            h[valid] = reward_range * np.sqrt(np.log(2.0 / delta) / (2.0 * np.maximum(self.final_num_pulls[valid], eps)))
            inv_h = np.zeros(self.num_arms, dtype=float)
            inv_h[valid] = 1.0 / (h[valid] + eps)
            inv_h_bar = np.mean(inv_h[valid])
            raw = np.zeros(self.num_arms, dtype=float)
            raw[valid] = (inv_h[valid] / max(inv_h_bar, eps)) ** alpha

        elif mode in ["bernstein", "bernstein_based", "bernstein-based"]:
            reward_range = reward_max - reward_min
            h = np.zeros(self.num_arms, dtype=float)
            h[valid] = (
                np.sqrt(
                    2.0 * self.final_var_hat[valid] * np.log(3.0 / delta)
                    / np.maximum(self.final_num_pulls[valid], eps)
                )
                + 3.0 * reward_range * np.log(3.0 / delta)
                / np.maximum(self.final_num_pulls[valid], eps)
            )
            inv_h = np.zeros(self.num_arms, dtype=float)
            inv_h[valid] = 1.0 / (h[valid] + eps)
            inv_h_bar = np.mean(inv_h[valid])
            raw = np.zeros(self.num_arms, dtype=float)
            raw[valid] = (inv_h[valid] / max(inv_h_bar, eps)) ** alpha

        else:
            raise ValueError(
                "Unknown mode: {}. Supported modes are: unweighted, beta, se, hoeffding, bernstein".format(mode)
            )

        clipped = np.zeros(self.num_arms, dtype=float)
        clipped[valid] = np.clip(raw[valid], w_min, w_max)
        weights[valid] = clipped[valid] / max(np.mean(clipped[valid]), eps)
        return weights

    def get_reward_weight_pairs(
        self,
        rewards,
        mode: str = "unweighted",
        alpha: float = 1.0,
        w_min: float = 0.3,
        w_max: float = 3.0,
        eps: float = 1e-6,
        delta: float = 0.05,
        reward_min: float = 0.0,
        reward_max: float = 1.0,
    ):
        rewards = np.asarray(rewards, dtype=float)
        if rewards.shape[0] != self.num_arms:
            raise ValueError(
                f"`rewards` length ({rewards.shape[0]}) must equal num_arms ({self.num_arms})."
            )

        weights = self.get_weights(
            mode=mode,
            alpha=alpha,
            w_min=w_min,
            w_max=w_max,
            eps=eps,
            delta=delta,
            reward_min=reward_min,
            reward_max=reward_max,
        )
        return list(zip(rewards.tolist(), weights.tolist()))

    def get_saved_weight_info(self):
        self.finalize_remaining_weight_info()
        return {
            "N_i": self.final_num_pulls.copy(),
            "j_i": self.final_active_size.copy(),
            "B_i": self.final_effective_budget.copy(),
            "var_hat_i": self.final_var_hat.copy(),
        }

    def update(self, arm, reward):
        # index = np.where(self.active_arms == arm)[0][0]
        # 更新拉臂后统计量
        self.num_pulls[arm] += 1
        n = self.num_pulls[arm]
        self.sample_mean[arm] = ((n - 1) / float(n)) * self.sample_mean[arm] + (1 / float(n)) * reward
        self.cumulative_rewards[arm] += reward
        self.reward_square_sums[arm] += reward * reward
        self.t += 1
        # 准备淘汰
        active_means = self.sample_mean[self.active_arms]
        if self.t >= self.threshold:
            # 组4：>改为>=，且至少拉过m次
            # 所有 active 都至少 m 次才开始淘汰
            min_reject_pulls = 4
            if np.min(self.num_pulls[self.active_arms]) < min_reject_pulls:
                return

            # 判断臂l是否符合淘汰条件
            l = int(self.active_arms[np.argmin(active_means)])  # 均值最小的active臂
            condition1 = (self.num_active_arms >= 2)
            if len(self.non_active_arms) > 0:
                # 原方法:淘汰保守
                # condition2 = self.num_pulls[l] > np.max(self.num_pulls[self.non_active_arms]) 
                # 组3：>改为>=
                condition2 = self.num_pulls[l] >= np.max(self.num_pulls[self.non_active_arms])
            else:
                condition2 = True
            if condition1:
                condition3 = (self.__CRA(l) or self.__CRC(l))
            else:
                condition3 = False

            if condition1 and condition2 and condition3:
                self.__save_weight_info(l)
                # reject arm l
                idx_l = np.where(self.active_arms == l)[0][0]
                self.active_arms = np.delete(self.active_arms, idx_l)
                self.non_active_arms = np.append(self.non_active_arms, int(l))
                self.num_active_arms -= 1
                print(
                    f"Round {self.t}, Rejected arm {l}, current active arms: {self.active_arms}, current sample mean: {self.sample_mean}")

    def update_good_m(self, arm, reward, good_m: int, min_reject_pulls: int = 4):
        """
        CR + Good-Arm-m:
        - Always update stats.
        - Only reject while |active| > good_m.
        - After reaching |active| <= good_m, freeze rejection and keep refining (stats only).
        """

        # -------- 1) 更新拉臂后统计量（始终执行） --------
        self.num_pulls[arm] += 1
        n = self.num_pulls[arm]

        # online mean update: mean <- mean + (reward - mean)/n
        self.sample_mean[arm] = self.sample_mean[arm] + (reward - self.sample_mean[arm]) / float(n)

        self.cumulative_rewards[arm] += reward
        self.reward_square_sums[arm] += reward * reward
        self.t += 1

        # -------- 2) 如果已经到 Good-Arm-m：冻结淘汰，进入精炼阶段 --------
        # 注意：这里不 break 外层循环，外层继续跑剩余预算，
        # choose_action 会把预算在 active 上近似均分。
        if len(self.active_arms) <= good_m:
            if not hasattr(self, "_refine_started") or (self._refine_started is False):
                self._refine_started = True
                print(
                    f"[CR->Refine] Enter refinement at t={self.t}: "
                    f"keep good_m={good_m}, active={len(self.active_arms)}"
                )
            return

        # -------- 3) 还没到 good_m，继续执行 CR（但要满足门槛） --------
        if self.t < self.threshold:
            return

        # 所有 active 都至少 min_reject_pulls 次才开始淘汰（你现在的稳定性保护）
        if np.min(self.num_pulls[self.active_arms]) < min_reject_pulls:
            return

        # 至少要有两个 active 才能淘汰
        if len(self.active_arms) < 2:
            return

        # -------- 4) 找当前最差臂 l，并判断是否淘汰 --------
        active_means = self.sample_mean[self.active_arms]
        l = int(self.active_arms[np.argmin(active_means)])  # 均值最小的 active 臂

        # condition2：>= 版本（你当前的加速淘汰策略）
        if len(self.non_active_arms) > 0:
            rej_max = np.max(self.num_pulls[self.non_active_arms])
            condition2 = self.num_pulls[l] >= rej_max
        else:
            condition2 = True

        if not condition2:
            return

        # condition3：CRA/CRC 证据
        condition3 = (self.__CRA(l) or self.__CRC(l))
        if not condition3:
            return

        # -------- 5) 执行淘汰（保证不会淘汰到 < good_m） --------
        # 这里 len(active_arms) > good_m 已经保证了淘汰一次后仍 >= good_m
        self.__save_weight_info(l)
        idx_l = np.where(self.active_arms == l)[0][0]
        self.active_arms = np.delete(self.active_arms, idx_l)
        self.non_active_arms = np.append(self.non_active_arms, int(l))
        self.num_active_arms -= 1  # 如果你一直维护这个计数

        print(
            f"Round {self.t}, Rejected arm {l}, "
            f"active={len(self.active_arms)} (target_m={good_m}), "
            f"active_arms={self.active_arms}"
        )

    def choose_action(self):
        # if never pulled, pull it
        if np.any(self.num_pulls == 0):
            return np.where(self.num_pulls == 0)[0][0]

        active_pulls = self.num_pulls[self.active_arms]

        return self.active_arms[np.argmin(active_pulls)]

    def __G_func(self, beta: float):
        return 1 / np.sqrt(beta) - 1

    def __CRA(self, l: int) -> bool:
        """
        Check if to reject arm l or not
        如果“其余平均 - 最差”大于阈值，就认为最差臂足够差，可以拒绝
        """
        mu_l = self.sample_mean[l]
        mu_k = self.sample_mean[self.active_arms]
        idx_l = np.where(self.active_arms == l)[0][0]
        mu_k = np.delete(mu_k, idx_l)
        mean_k = np.mean(mu_k)
        min_diff = mean_k - mu_l
        beta = sum([self.num_pulls[i] * self.__log_bar(self.num_active_arms) for i in self.active_arms]) / (
                    self.T - sum([self.num_pulls[i] for i in self.non_active_arms]))
        threshold = self.__G_func(beta)
        # print(f"CR-A check: Round {self.t}, beta: {beta}, threshold: {threshold}, min_diff: {min_diff}")

        return min_diff > threshold

    def __CRC(self, l: int) -> bool:
        """
        Check if to reject arm l or not via CR-A
        如果“与第二差的差距”也超过阈值，则拒绝 l。（更保守）
        """
        mu_l = self.sample_mean[l]
        mu_k = self.sample_mean[self.active_arms]
        differences = mu_k - mu_l
        idx_l = np.where(self.active_arms == l)[0][0]
        differences = np.delete(differences, idx_l)
        min_diff = np.min(differences)
        beta = sum([self.num_pulls[i] * self.__log_bar(self.num_active_arms) for i in self.active_arms]) / (
                    self.T - sum([self.num_pulls[i] for i in self.non_active_arms]))
        threshold = self.__G_func(beta)

        # print(f"CR-C check: Round {self.t}, beta: {beta}, threshold: {threshold}, diff: {min_diff}")

        return min_diff > threshold

    def best_arm(self):

        if len(self.active_arms) == 0:
            breakpoint()
        return self.active_arms[np.argmax(self.sample_mean[self.active_arms])]

    def reset(self):
        self.active_arms = np.arange(self.num_arms)
        self.num_active_arms = len(self.active_arms)
        self.non_active_arms = np.array([], dtype=int)

        self.num_pulls = np.zeros(self.num_active_arms, dtype=float)
        self.sample_mean = np.zeros(self.num_active_arms, dtype=float)
        self.cumulative_rewards = np.zeros(self.num_arms, dtype=float)

        self.reward_square_sums = np.zeros(self.num_arms, dtype=float)
        self.final_num_pulls = np.zeros(self.num_arms, dtype=float)
        self.final_active_size = np.ones(self.num_arms, dtype=float)
        self.final_effective_budget = np.full(self.num_arms, max(float(self.T), 1.0), dtype=float)
        self.final_var_hat = np.zeros(self.num_arms, dtype=float)
        self.weight_info_finalized = np.zeros(self.num_arms, dtype=bool)

        self.t = 0

    def get_sample_mean(self):

        return self.sample_mean


if __name__ == "__main__":
    bandit = ContinuousRejects(num_arms=10, T=10)
    print(bandit.choose_action())
