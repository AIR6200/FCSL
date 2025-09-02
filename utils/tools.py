import copy
import math
from collections import Counter
import random
import torch.backends.cudnn as cudnn
import numpy as np
import torch
import torch.nn.functional as F
from datetime import datetime
import thop

def calculate_median(arr):
    sorted_arr = sorted(arr)
    mid_index = len(arr) // 2
    if len(arr) % 2 == 0:
        return (sorted_arr[mid_index - 1] + sorted_arr[mid_index]) / 2
    else:
        return sorted_arr[mid_index]


def Counter_And_Entropy(data_set):
    """
    计算数据集的标签多样性 (S_DIV).
    对应论文 Eq. (8).
    :param data_set: 数据集.
    :return: 标签多样性 (Shannon Entropy).
    """
    target_list = []
    for i in range(len(data_set)):
        _, target = data_set[i]
        target_list.append(target)
    counts = len(target_list)
    if counts == 0:
        return 0
    counter = Counter(target_list)
    prob = {i[0]: i[1] / counts for i in counter.items()}
    H = - sum([p * math.log2(p) for p in prob.values()])
    return H

def lookfor_maxindex(N,k):
    fdict = {}
    for a in range(len(N)):
        fdict[a] = N[a]
    fsort = dict(sorted(fdict.items(), key=lambda x: x[1], reverse=True))
    max_index = list(fsort.keys())[0:k]
    return max_index


def refine_as_not_true(logits, targets, num_classes):
    nt_positions = torch.arange(0, num_classes).to(logits.device)
    nt_positions = nt_positions.repeat(logits.size(0), 1)
    nt_positions = nt_positions[nt_positions[:, :] != targets.view(-1, 1)]
    nt_positions = nt_positions.view(-1, num_classes - 1)
    logits = torch.gather(logits, 1, nt_positions)
    return logits


def label_counter(data_set):
    # 该函数在原代码中计算一种基于方差的指标，但在新逻辑中不再直接用于客户端选择.
    # 我们保留它，但主要使用 get_local_data_distribution.
    variance = 0
    target_list = []
    for i in range(len(data_set)):
        _, target = data_set[i]
        target_list.append(target)
    dict = Counter(target_list)
    mean = 1 / len(target_list)
    for key in dict:
        value = dict[key]/len(target_list)
        s = np.square(value-mean)
        variance += s
    return dict,variance


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.deterministic = True

# 计算本地数据真实类分布 P_t
def get_local_data_distribution(train_dataset, num_classes):
    """
    计算客户端本地数据的真实类别分布 (Phi_t).
    对应论文 Eq. (5) 的一部分.
    :param train_dataset: 客户端的本地数据集.
    :param num_classes: 数据集总类别数.
    :return: 归一化的类别分布向量.
    """
    label_counts = Counter(train_dataset.dataset.targets[i] for i in train_dataset.idxs)
    class_counts = np.zeros(num_classes)
    for label, count in label_counts.items():
        class_counts[label] = count
    total_samples = sum(label_counts.values())
    if total_samples == 0:
        return np.zeros(num_classes)
    return class_counts / total_samples


# 计算全局模型在本地数据上的预测类分布 P_p
def get_model_output_distribution(client_model, server_model, train_loader, device):
    client_model.eval()
    server_model.eval()
    # [最终修复] 使其能够识别最新的 ResNet18ServerNetwork 模型结构
    # 最新的服务器模型有一个名为 .server_model 的 nn.Sequential 容器,
    # 最后一层 (-1) 就是我们需要的 nn.Linear 分类层。
    try:
        output_dim = server_model.server_model[-1].out_features
    except AttributeError:
        # 保留旧的逻辑作为后备，以防万一
        try:
            output_dim = server_model.fc.out_features
        except AttributeError:
            output_dim = server_model.back_model[-1].out_features

    softmax_outputs = np.zeros((len(train_loader.dataset), output_dim))
    idx = 0
    with torch.no_grad():
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            # 先通过client-model
            client_output = client_model(data)
            # 然后通过server-model
            server_output = server_model(client_output)
            # 使用softmax获取概率分布
            softmax_outputs[idx:idx + len(target)] = F.softmax(server_output, dim=1).cpu().numpy()
            idx += len(target)
    # 计算每个类别的平均概率
    return np.mean(softmax_outputs, axis=0)

# (保持PFSL模式的函数不变)
def get_model_output_distribution_PFSL(front_model, center_model, back_model, train_loader, device):
    front_model.eval()
    center_model.eval()
    back_model.eval()
    try:
        output_dim = back_model.back_model[-1].out_features
    except:
        output_dim = back_model.block3[-1].out_features
    softmax_outputs = np.zeros((len(train_loader.dataset), output_dim))
    idx = 0
    with torch.no_grad():
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            front_output = front_model(data)
            center_output = center_model(front_output)
            back_output = back_model(center_output)
            softmax_outputs[idx:idx + len(target)] = F.softmax(back_output, dim=1).cpu().numpy()
            idx += len(target)
    return np.mean(softmax_outputs, axis=0)


def kl_divergence(p, q):
    p = np.clip(p, 1e-10, 1)
    q = np.clip(q, 1e-10, 1)
    return np.sum(p * np.log(p / q))

def js_divergence(p_data, p_model):
    """
    计算性能差异度 (Performance Discrepancy, PD).
    对应论文 Eq. (5).
    :param p_data: 本地数据真实分布 (Phi_t).
    :param p_model: 全局模型预测分布 (Phi_p).
    :return: JS 散度值.
    """
    m = 0.5 * (p_data + p_model)
    return 0.5 * (kl_divergence(p_data, m) + kl_divergence(p_model, m))

def calculate_distribution_discrepancy(local_dist, num_classes):
    """
    计算分布差异度 (S_DIS).
    对应论文 Eq. (7).
    :param local_dist: 客户端本地数据分布.
    :param num_classes: 数据集总类别数.
    :return: 分布差异度分数.
    """
    if num_classes == 0:
        return 0
    uniform_dist = 1 / num_classes
    return np.sqrt(np.sum(np.square(local_dist - uniform_dist)))

def apply_laplace_mechanism(raw_score, sensitivity, epsilon):
    """
    应用拉普拉斯机制添加差分隐私噪声.
    对应论文 Eq. (9).
    :param raw_score: 原始分数.
    :param sensitivity: 查询的敏感度 (Delta S).
    :param epsilon: 隐私预算.
    :return: 添加噪声后的分数.
    """
    if epsilon == 0:
        # 避免除以零错误，在隐私预算为0时不添加噪声
        return raw_score
    scale = sensitivity / epsilon
    noise = np.random.laplace(0, scale)
    return raw_score + noise

def get_size_in_bytes(obj):
    """
    计算一个PyTorch对象（如模型状态字典或张量）占用的字节大小。
    """
    if isinstance(obj, torch.Tensor):
        return obj.element_size() * obj.nelement()
    elif isinstance(obj, dict):
        return sum(get_size_in_bytes(v) for v in obj.values())
    elif isinstance(obj, list):
        return sum(get_size_in_bytes(v) for v in obj)
    return 0

# 定义一个函数，用于记录当前时间与开始时间的秒数差
def record_time(start_time):
    current_time = datetime.now()  # 获取当前时间
    time_diff = current_time - start_time  # 计算时间差
    seconds_diff = int(time_diff.total_seconds())  # 将时间差转换为秒数
    return seconds_diff


# Add this code to the end of FCSL/utils/tools.py

try:
    from thop import profile
except ImportError:
    print("Warning: Thop library not found. FLOPs calculation will be skipped. Please install with 'pip install thop'")
    profile = None


def calculate_average_flops(selected_clients, server, conf, type,local_epochs_list=None):
    """
    Calculates and returns the average computational FLOPs for the selected clients in a round.
    """
    if not profile or not selected_clients:
        return 0.0
    device = server.device
    dataset_type = conf.get('type', 'cifar10')
    if dataset_type in ['cifar10', 'cifar100']:
        dummy_input = torch.randn(1, 3, 32, 32).to(device)
    elif dataset_type in ['mnist', 'fmnist']:
        dummy_input = torch.randn(1, 1, 28, 28).to(device)
    else:
        dummy_input = torch.randn(1, 3, 32, 32).to(device)

    total_round_flops = 0.0
    for i, client in enumerate(selected_clients):

        if type in {"FCSL_v2_time", "PFSL_time"}:
            temp_front = copy.deepcopy(client.local_front).to(device).eval()
            temp_back = copy.deepcopy(client.local_back).to(device).eval()
            temp_center = server.center.to(device).eval()
            flops_front, _ = thop.profile(temp_front, inputs=(dummy_input,), verbose=False)
            with torch.no_grad():
                smashed_data = temp_front(dummy_input)
                center_output = temp_center(smashed_data)
            flops_back, _ = thop.profile(temp_back, inputs=(center_output,), verbose=False)

            single_pass_flops = (flops_front + flops_back) * 2
            num_local_epochs = conf["local_epochs"]["General"]

        elif type == "FL":
            # --- [CORE FIX] ---
            # Also apply .eval() mode here for consistency and robustness
            temp_model = copy.deepcopy(client.local_model).to(device).eval()
            # --- [END OF FIX] ---

            flops_total, _ = thop.profile(temp_model, inputs=(dummy_input,), verbose=False)
            single_pass_flops = flops_total * 2
            if local_epochs_list:
                num_local_epochs = local_epochs_list[i]
            else:
                num_local_epochs = conf.get("local_epochs", {}).get("General", 1)
        else:
            temp_client = copy.deepcopy(client.local_model).to(device).eval()
            temp_server = copy.deepcopy(server.local_model).to(device).eval()
            flops_front, _ = thop.profile(temp_client, inputs=(dummy_input,), verbose=False)
            with torch.no_grad():
                smashed_data = temp_client(dummy_input)
            flops_back, _ = thop.profile(temp_server, inputs=(smashed_data,), verbose=False)
            single_pass_flops = (flops_front + flops_back) * 2
            num_local_epochs = conf["local_epochs"]["General"]

        num_batches = len(client.train_loader)
        total_client_flops = single_pass_flops * num_batches * num_local_epochs
        total_round_flops += total_client_flops

    avg_round_flops = total_round_flops / len(selected_clients) if selected_clients else 0
    return avg_round_flops / 1e9


def profile_clients_for_completion_time(clients_to_profile, server, fedserver, conf):
    print("--- Starting Client Profiling Round ---")
    # 1. 从配置文件中获取当前正在运行的框架类型
    #    我们假设FCSL/PFSL等属于"SFL"类型，而SFL_v1/SFL_v2等属于"Split_FL"类型
    framework_type = conf.get("framework")  # 默认为SFL
    # 2. 计算本轮的平均计算开销 (FLOPs)
    gflops_per_client = calculate_average_flops(clients_to_profile, server, conf,
                                                type=framework_type)
    # 3. 根据框架类型，精确计算一次通信的成本 (MB)
    client = clients_to_profile[0]  # 使用一个客户端作为代表来获取模型大小

    # --- [核心补全与修改] ---
    if framework_type in {"FCSL_v2_time", "PFSL_time"}:
        # --- 场景一：FCSL / PFSL (三段式拆分学习) ---
        # a. 模型参数通信
        up_model_mb = (get_size_in_bytes(client.local_front.state_dict()) +
                       get_size_in_bytes(client.local_back.state_dict())) / (1024 * 1024)
        down_model_mb = (get_size_in_bytes(fedserver.global_front.state_dict()) +
                         get_size_in_bytes(fedserver.global_back.state_dict())) / (1024 * 1024)

        # b. 交互数据通信 (基于一个批次的数据)
        dataset_type = conf.get('type', 'cifar10')
        if dataset_type in ['cifar10', 'cifar100']:
            dummy_input = torch.randn(conf['batch_size'], 3, 32, 32).to(server.device)
        else:  # mnist, fmnist
            dummy_input = torch.randn(conf['batch_size'], 1, 28, 28).to(server.device)

        temp_front = client.local_front.to(server.device).eval()
        temp_center = server.center.to(server.device).eval()

        with torch.no_grad():
            smashed_data = temp_front(dummy_input)
            center_output = temp_center(smashed_data)
            smashed_data.requires_grad_(True)
            center_output.requires_grad_(True)
            # 模拟一次反向传播以获取梯度的尺寸
            center_output.backward(torch.ones_like(center_output))
            smashed_data.backward(torch.ones_like(smashed_data))

        up_interaction_mb = (get_size_in_bytes(smashed_data) + get_size_in_bytes(center_output.grad)) / (
                    1024 * 1024)
        down_interaction_mb = (get_size_in_bytes(center_output) + get_size_in_bytes(smashed_data.grad)) / (
                    1024 * 1024)

    else:  # 默认处理所有其他类型的联邦分割学习 (两段式)
        # a. 模型参数通信
        up_model_mb = get_size_in_bytes(client.local_model.state_dict()) / (1024 * 1024)
        # 在这些框架中，全局模型就是客户端模型聚合而来的，因此尺寸相同
        down_model_mb = up_model_mb

        # b. 交互数据通信
        dataset_type = conf.get('type', 'cifar10')
        if dataset_type in ['cifar10', 'cifar100']:
            dummy_input = torch.randn(conf['batch_size'], 3, 32, 32).to(server.device)
        else:  # mnist, fmnist
            dummy_input = torch.randn(conf['batch_size'], 1, 28, 28).to(server.device)

        temp_client_model = client.local_model.to(server.device).eval()
        temp_server_model = server.local_model.to(server.device).eval()

        smashed_data = temp_client_model(dummy_input)
        smashed_data.requires_grad_(True)
        # 模拟一次反向传播以获取梯度的尺寸
        output = temp_server_model(smashed_data)
        output.backward(torch.ones_like(output))

        up_interaction_mb = get_size_in_bytes(smashed_data) / (1024 * 1024)
        down_interaction_mb = get_size_in_bytes(smashed_data.grad) / (1024 * 1024)

    # 4. 遍历每个客户端，更新其 ct 值
    for c in clients_to_profile:
        num_batches = len(c.train_loader)

        # 计算该客户端一轮的总通信量
        total_up_mb = up_model_mb + (up_interaction_mb * num_batches)
        total_down_mb = down_model_mb + (down_interaction_mb * num_batches)
        client_comm_mb = {'up': total_up_mb, 'down': total_down_mb}

        # 调用客户端自己的方法来计算并存储ct
        c.calculate_completion_time(gflops_per_client, client_comm_mb)
    print("--- Client Profiling Round Finished ---")

