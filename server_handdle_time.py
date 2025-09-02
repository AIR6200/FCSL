import os
import pickle
import models, torch
import copy
import numpy as np
import math
import random


class Server(object):

    def __init__(self, conf):

        self.conf = conf
        self.local_model = models.get_model(self.conf["server_model_name"],num_dataclasses=self.conf["num_dataclasses"])
        self.global_model = models.get_model(self.conf["server_model_name"],num_dataclasses=self.conf["num_dataclasses"])

        # only use in PFSL
        #self.center = models.get_model("ResNet18_PFSL_center")
        self.center = models.get_model(self.conf["server_model_center_name"])
        # self.center = models.get_model("LeNet_PFSL_center")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.optimizer = torch.optim.SGD(self.local_model.parameters(), lr=self.conf['lr'], momentum=self.conf['momentum'], weight_decay=5e-4)

    def aggregation(self, w, weight_list):
        w_adp = copy.deepcopy(w[0])
        for k in w_adp.keys():
            w_adp[k] = w_adp[k] * weight_list[0]
        for k in w_adp.keys():
            for j in range(1, len(w)):
                weight = weight_list[j]
                w[j][k] = weight * w[j][k]
                w_adp[k] = w[j][k] + w_adp[k]
        return w_adp

    def adjust_optimizer(self, rate):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.conf['lr'] * rate

    def calculate_knowledge_density_with_topsis(self, noisy_metrics, num_clients, ablation_mode=None):
        """
        (服务器端执行) 使用带有熵权的TOPSIS方法计算所有客户端的知识密度 (KD).
        对应论文 Eq. (10a), (10b), (10c), (11).
        :param noisy_metrics: 一个列表，每个元素是客户端的(noisy_s_size, noisy_s_dis, noisy_s_div).
        :param num_clients: 客户端总数.
        :return: 一个包含所有客户端KD分数的numpy数组.
        """
        # 步骤1: 构建决策矩阵并归一化 - Eq. (10a)
        decision_matrix = np.array(noisy_metrics)

        # --- 消融逻辑 ---
        # 通过将某一列的值设为常数，可以使其在该次TOPSIS计算中的权重为0，从而实现“消融”
        if ablation_mode == 'SIZE':
            print("  [Ablation Data_Size]: Ignoring S_SIZE (data quantity).")
            decision_matrix[:, 0] = 1.0  # 将第一列（s_size）设为常数
        elif ablation_mode == 'DIS':
            print("  [Ablation Data_Discrepancy]: Ignoring S_DIS (distribution discrepancy).")
            decision_matrix[:, 1] = 1.0  # 将第二列（s_dis）设为常数
        elif ablation_mode == 'DIV':
            print("  [Ablation Label_Diversity]: Ignoring S_DIV (label diversity).")
            decision_matrix[:, 2] = 1.0  # 将第三列（s_div）设为常数
        # --- 消融逻辑结束 ---


        normalized_matrix = np.zeros_like(decision_matrix, dtype=float)
        # S_SIZE (benefit): min-max normalization -> 越高越好，值越大越接近1
        max_size = np.max(decision_matrix[:, 0])
        min_size = np.min(decision_matrix[:, 0])
        normalized_matrix[:, 0] = (decision_matrix[:, 0] - min_size) / (max_size - min_size) if max_size > min_size else 1.0

        # S_DIS (cost): max-min normalization -> 越低越好，值越小越接近1
        max_dis = np.max(decision_matrix[:, 1])
        min_dis = np.min(decision_matrix[:, 1])
        normalized_matrix[:, 1] = (max_dis - decision_matrix[:, 1]) / (max_dis - min_dis) if max_dis > min_dis else 1.0

        # S_DIV (benefit): min-max normalization -> 越高越好，值越大越接近1
        max_div = np.max(decision_matrix[:, 2])
        min_div = np.min(decision_matrix[:, 2])
        normalized_matrix[:, 2] = (decision_matrix[:, 2] - min_div) / (max_div - min_div) if max_div > min_div else 1.0

        V = normalized_matrix

        # 步骤2: 计算熵权 - Eq. (10b), (10c)
        P = V / V.sum(axis=0)
        P = np.clip(P, 1e-10, 1)  # 避免log(0)
        E = - (1 / np.log(num_clients)) * np.sum(P * np.log(P), axis=0)
        weights = (1 - E) / (3 - np.sum(E))  # w_j

        # 步骤3: 加权TOPSIS计算KD分数 - Eq. (11)
        A_plus = np.ones(3)  # Positive-Ideal Solution (1,1,1)
        A_minus = np.zeros(3)  # Negative-Ideal Solution (0,0,0)

        d_plus = np.sqrt(np.sum(weights * (V - A_plus) ** 2, axis=1))
        d_minus = np.sqrt(np.sum(weights * (V - A_minus) ** 2, axis=1))

        kd_scores = d_minus / (d_plus + d_minus)
        return kd_scores

    def fairness_aware_client_selection(self, clients, current_round):
        """
        (服务器端执行) 实现基于公平性效用函数的客户端选择算法。
        【最终版修改】: 采用基于IQR异常值检测的动态、无超参数混合选择机制。
        对应论文 Eq. (15), (16).
        :param clients: 所有客户端对象的列表.
        :param current_round: 当前全局轮次.
        :return: 被选中的客户端对象列表.
        """
        # --- [新增逻辑] 无超参数的动态决策机制 ---
        # 1. 至少需要几个客户端才能进行有意义的分布判断
        if len(clients) < 4:
            # 如果客户端数量太少，则默认使用原始算法
            strategy = 'utility'
        else:
            # 2. 获取所有客户端的平滑后PD值
            all_smoothed_pd = np.array([c.smoothed_pd for c in clients])
            # 3. 使用IQR方法检测异常值
            q1 = np.percentile(all_smoothed_pd, 25)
            q3 = np.percentile(all_smoothed_pd, 75)
            iqr = q3 - q1
            # 定义异常值的边界（这是统计学通用标准，非可调超参数）
            outlier_upper_bound = q3 + 1.5 * iqr
            # 4. 判断是否存在至少一个“高PD”的异常客户端
            # 增加一个微小的量(1e-9)来处理所有PD值都为0的极端情况
            has_outliers = np.any(all_smoothed_pd > outlier_upper_bound + 1e-9)

            if has_outliers:
                # 如果存在异常值，说明是Non-IID环境，使用效用选择
                strategy = 'utility'
                print("  Outliers detected in PD distribution. Strategy: UTILITY-BASED.")
            else:
                # 如果不存在异常值，说明是近似IID环境，使用随机选择
                strategy = 'utility'

        # --- 根据选定策略执行客户端选择 ---
        if strategy == 'random':
            # --- 策略一: 近似IID数据，使用随机选择 ---
            #participation_rate = self.conf.get('selection', {}).get('participation_rate', 0.7)
            #num_to_select = int(len(clients) * participation_rate)
            #selected_clients = random.sample(clients, num_to_select)

            for c in clients:
                delta_t = current_round - c.last_selected_round
                if c.ct > 0:
                    fairness_bonus = 1 + np.log(1 + delta_t)
                    c.utility_score = fairness_bonus
                else:
                    c.utility_score = 0
            sorted_clients = sorted(clients, key=lambda c: c.utility_score, reverse=True)
            selected_clients = []
            total_ct = 0.0
            completion_times = 0.00
            for c in clients:
                completion_times += c.ct
            average_completion_time = completion_times / len(clients)
            ct_deadline = average_completion_time * self.conf['num_users'] * self.conf['selection'][
                'participation_rate']
            for c in sorted_clients:
                if total_ct + c.ct <= ct_deadline:
                    selected_clients.append(c)
                    total_ct += c.ct

        else:  # strategy == 'utility'
            # --- 策略二: Non-IID数据，使用原始的基于效用的选择算法 ---
            for c in clients:
                delta_t = current_round - c.last_selected_round
                if c.ct > 0:
                    fairness_bonus = 1 + c.smoothed_pd * np.log(1 + delta_t)
                    c.utility_score = (c.kd / c.ct) * fairness_bonus
                else:
                    c.utility_score = 0

            sorted_clients = sorted(clients, key=lambda c: c.utility_score, reverse=True)

            selected_clients = []
            total_ct = 0.0
            completion_times = 0.00
            for c in clients:
                completion_times += c.ct

            average_completion_time = completion_times / len(clients)
            ct_deadline = average_completion_time * self.conf['num_users'] * self.conf['selection'][
                'participation_rate']

            for c in sorted_clients:
                if total_ct + c.ct <= ct_deadline:
                    selected_clients.append(c)
                    total_ct += c.ct

        # 确保被选中的客户端的last_selected_round得到更新
        for c in selected_clients:
            c.last_selected_round = current_round

        return selected_clients



    def fairness_aware_client_selection_old(self, clients, current_round):
        """
        (服务器端执行) 实现基于公平性效用函数的客户端选择算法.
        对应论文 Eq. (15), (16).
        但是他面对近似于IID分布的数据时（比如当狄利克雷分布=0.9时），处理效果不好
        :param clients: 所有客户端对象的列表.
        :param current_round: 当前全局轮次.
        :return: 被选中的客户端对象列表.
        """
        # 计算所有客户端的效用分数 U_i^t
        for c in clients:
            delta_t = current_round - c.last_selected_round

            # 对应 Eq. (16)
            if c.ct > 0:
                fairness_bonus = 1 + c.smoothed_pd * np.log(1 + delta_t)
                c.utility_score = (c.kd / c.ct) * fairness_bonus
            else:
                c.utility_score = 0

        # 根据效用分数降序排序
        sorted_clients = sorted(clients, key=lambda c: c.utility_score, reverse=True)

        # 贪心算法解决0/1背包问题 (Eq. 15)
        selected_clients = []
        total_ct = 0.0
        completion_times = self.conf['completion_times']
        average_completion_time = sum(completion_times) / len(completion_times)
        ct_deadline = average_completion_time * self.conf['num_users'] * self.conf['selection']['participation_rate']

        for c in sorted_clients:
            if total_ct + c.ct <= ct_deadline:
                selected_clients.append(c)
                total_ct += c.ct

        return selected_clients

    def FedAvg(self, w_locals_client):
        """
        对应 server.py 的 aggregate_model_dict 函数：简单的等权重平均。
        """
        with torch.no_grad():
            para_delta = copy.deepcopy(w_locals_client[0])
            for k in para_delta.keys():
                # 累加所有客户端的模型参数
                for i in range(1, len(w_locals_client)):
                    para_delta[k] += w_locals_client[i][k].to(self.device)
                # 除以客户端数量进行平均
                para_delta[k] = torch.div(para_delta[k], len(w_locals_client))
        return para_delta