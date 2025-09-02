import models, torch, copy
from torch.autograd import Variable
import numpy as np
from utils import tools
from torch.utils.data import DataLoader, RandomSampler, BatchSampler
import math
import random


class Client(object):

    def __init__(self, conf, train_dataset, id=-1):

        self.conf = conf
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 模型初始化
        self.local_model = models.get_model(self.conf["client_model_name"])
        self.local_front = models.get_model(self.conf["client_model_front_name"])
        self.local_back = models.get_model(self.conf["client_model_back_name"], num_dataclasses=self.conf['num_dataclasses'])

        self.client_id = id
        self.train_dataset = train_dataset

        device_types = list(conf.get("device_computation_power").keys())
        network_types = list(conf.get("network_bandwidth").keys())
        self.device_type = random.choice(device_types)
        self.network_type = random.choice(network_types)

        # 3. 获取对应的具体数值
        self.computation_power_gflops = conf["device_computation_power"][self.device_type]
        self.bandwidth_mbps = conf["network_bandwidth"][self.network_type]

        # 初始化客户端状态信息
        self.pd = 0.0
        self.smoothed_pd = 0.0
        self.s_size = 0.0
        self.s_dis = 0.0
        self.s_div = 0.0
        self.kd = 0.0
        self.utility_score = 0.0
        self.last_selected_round = -1

        self.p_data = tools.get_local_data_distribution(self.train_dataset, num_classes=self.conf['num_dataclasses'])

        def collate_fn(batch):
            data, targets = zip(*batch)
            return torch.stack(data).to(self.device), torch.tensor(targets).to(self.device)

        self.sampler = BatchSampler(RandomSampler(self.train_dataset), self.conf["batch_size"], drop_last=True)
        self.train_loader = DataLoader(self.train_dataset, batch_sampler=self.sampler, collate_fn=collate_fn)
        self.optimizer = torch.optim.SGD(self.local_model.parameters(), lr=self.conf['lr'],
                                         momentum=self.conf['momentum'], weight_decay=5e-4)

    def calculate_performance_discrepancy(self, global_round, front_model, center_model, back_model):
        """
        计算并平滑性能差异度 (PD).
        对应论文 Eq. (5) 和 Eq. (13).
        """
        p_model = tools.get_model_output_distribution_PFSL(front_model, center_model, back_model, self.train_loader, device=self.device)
        self.pd = tools.js_divergence(self.p_data, p_model)

        t = global_round + 1
        if t == 1:
            self.smoothed_pd = self.pd
        else:
            self.smoothed_pd = (t - 1) / t * self.smoothed_pd + (1 / t) * self.pd

    def calculate_performance_discrepancy_v1(self, global_round, client_model, server_model):
        """
        计算并平滑性能差异度 (PD).
        对应论文 Eq. (5) 和 Eq. (13).
        """
        p_model = tools.get_model_output_distribution(client_model, server_model, self.train_loader, device=self.device)
        self.pd = tools.js_divergence(self.p_data, p_model)

        t = global_round + 1
        if t == 1:
            self.smoothed_pd = self.pd
        else:
            self.smoothed_pd = (t - 1) / t * self.smoothed_pd + (1 / t) * self.pd

    def calculate_knowledge_density_sub_metrics(self):
        """
        计算知识密度的三个原始子指标分数.
        对应论文 Eq. (6), (7), (8).
        """
        self.s_size = len(self.train_dataset)
        self.s_dis = tools.calculate_distribution_discrepancy(self.p_data, self.conf['num_dataclasses'])
        self.s_div = tools.Counter_And_Entropy(self.train_dataset)

        return self.s_size, self.s_dis, self.s_div

    def get_noisy_sub_metrics(self):
        """
        为子指标添加差分隐私噪声.
        对应论文 Eq. (9).
        """
        epsilon_t_i = self.conf['dp']['epsilon_max'] * np.exp(-self.smoothed_pd)

        delta_s_size = self.conf['dp']['delta_s_size']
        delta_s_dis = self.conf['dp']['delta_s_dis']
        delta_s_div = self.conf['dp']['delta_s_div']

        noisy_s_size = tools.apply_laplace_mechanism(self.s_size, delta_s_size, epsilon_t_i)
        noisy_s_dis = tools.apply_laplace_mechanism(self.s_dis, delta_s_dis, epsilon_t_i)
        noisy_s_div = tools.apply_laplace_mechanism(self.s_div, delta_s_div, epsilon_t_i)

        return noisy_s_size, noisy_s_dis, noisy_s_div

    def random_device_performance(self):
        device_types = list(self.conf.get("device_computation_power").keys())
        network_types = list(self.conf.get("network_bandwidth").keys())
        self.device_type = random.choice(device_types)
        self.network_type = random.choice(network_types)
        self.computation_power_gflops = self.conf["device_computation_power"][self.device_type]
        self.bandwidth_mbps = self.conf["network_bandwidth"][self.network_type]

    def calculate_completion_time(self, client_gflops, client_comm_mb):
        """
        根据本轮的计算量(GFLOPs)和通信量(MB)，模拟并更新客户端的完成时间。
        """
        computation_time = client_gflops / self.computation_power_gflops
        communication_time = client_comm_mb['up'] / self.bandwidth_mbps + \
                             client_comm_mb['down'] / self.bandwidth_mbps
        self.ct = computation_time + communication_time
        return self.ct

    def configure_training_params(self):
        """
        根据平滑后的PD动态配置批量大小和学习率.
        [核心修正] 修正了PD的调节逻辑，将其从惩罚项改为奖励项。
        """
        # --- [核心修正] ---
        # 将缩放因子从 self.smoothed_pd 改为 (1.0 + self.smoothed_pd)
        # 这样当PD为0时，缩放因子为1（保持不变）
        # 当PD大于0时，缩放因子大于1（加速训练）
        scaling_factor = 1.0 + self.smoothed_pd

        new_batch_size = int(scaling_factor * self.conf['batch_size'])
        # 确保批量大小不会过大或过小
        self.sampler.batch_size = max(2, min(new_batch_size, self.conf['batch_size'] * 2))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = scaling_factor * self.conf['lr']