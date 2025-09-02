import argparse, json
import copy
import math
import time

from datasets import partition_data
import numpy as np
import torch, random
from server_handdle_time import *
from client_handdle_time import *
from fed_server import *
import models, datasets
from utils import tools, datasplit
from datetime import datetime
import torch.nn.functional as F

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FCSL')
    parser.add_argument('-c', '--conf', dest='conf')
    # --- [核心新增] ---
    parser.add_argument('--ablation', type=str, default=None,
                        help="Ablation mode: 'SIZE' (no s_size), 'DIS' (no s_dis), or 'DIV' (no s_div)")
    # --- [新增结束] ---
    args = parser.parse_args()

    with open(args.conf, 'r') as f:
        conf = json.load(f)
        print(conf)

    tools.setup_seed(conf["seed"])
    train_datasets, eval_datasets, user_groups, _ = partition_data(conf["data_path"], conf["type"],
                                                                   conf['non_iid']["type"],
                                                                   conf['non_iid']['dirichlet_beta'], conf["num_users"])
    test_loader = torch.utils.data.DataLoader(eval_datasets, batch_size=conf["batch_size"], shuffle=False,
                                              num_workers=4, pin_memory=True)

    clients = []
    distill_acc = []
    server = Server(conf)
    fedserver = Fed_server(conf)

    for c in range(conf["num_users"]):
        client_tran_dataset = datasplit.DatasetSplit(train_datasets, user_groups[c])
        clients.append(Client(conf, client_tran_dataset, c))

    total_upload_cost_mb = 0.0
    total_download_cost_mb = 0.0

    noisy_sub_metrics = []
    for c in clients:
        c.calculate_knowledge_density_sub_metrics()
        noisy_metrics = c.get_noisy_sub_metrics()
        noisy_sub_metrics.append(noisy_metrics)

    kd_scores = server.calculate_knowledge_density_with_topsis(noisy_sub_metrics, conf["num_users"], ablation_mode=args.ablation)
    for i, c in enumerate(clients):
        c.kd = kd_scores[i]

    print(f"{conf['num_users']} clients initialized.")
    start_time = datetime.now()
    print("Start time:", start_time.strftime("%Y-%m-%d %H:%M:%S"))

    total_simulated_time = 0.0
    total_round_gflops = 0.00
    print("\n\n")


    for e in range(conf["global_epochs"]):
        print(f"\n\n----- Global Epoch: {e} -----")

        print("Step 1: All clients estimating their states...")
        if e == 0 or e % 5 == 0:
            for c in clients:
                c.calculate_performance_discrepancy(e, fedserver.global_front, server.center, fedserver.global_back)
                c.random_device_performance()
            tools.profile_clients_for_completion_time(clients, server, fedserver, conf)

        #participation_rate = conf.get('selection', {}).get('participation_rate', 0.7)
        #num_to_select = int(len(clients) * participation_rate)
        #activtate_clients = random.sample(clients, num_to_select)

        print("Step 2: Server selecting clients...")
        selected_clients = server.fairness_aware_client_selection(clients, e)
        for c in selected_clients:
            c.last_selected_round = e
        print(f"Selected clients ({len(selected_clients)}/{conf['num_users']}): {[c.client_id for c in selected_clients]}")

        # 初始化本轮各类通信开销
        round_model_upload_bytes = 0
        round_model_download_bytes = 0
        round_upload_interaction_bytes = 0
        round_download_interaction_bytes = 0

        # 计算【模型参数】的下行流量
        if selected_clients:
            global_front_size = tools.get_size_in_bytes(fedserver.global_front.state_dict())
            global_back_size = tools.get_size_in_bytes(fedserver.global_back.state_dict())
            round_model_download_bytes = (global_front_size + global_back_size) * len(selected_clients)


        print("Step 3: Local Training & Communication Simulation...")
        w_locals_front = []
        w_locals_back = []
        client_kd_scores_for_agg = []
        server_computation_time = 0.0

        for c in selected_clients:
            for name, param in fedserver.global_front.state_dict().items():
                c.local_front.state_dict()[name].copy_(param.clone())
            for name, param in fedserver.global_back.state_dict().items():
                c.local_back.state_dict()[name].copy_(param.clone())

            for param in c.local_front.parameters():
                param.requires_grad = True
            for param in c.local_back.parameters():
                param.requires_grad = True
            for param in server.center.parameters():
                param.requires_grad = True

            c.configure_training_params()
            optimizer_front = torch.optim.SGD(c.local_front.parameters(), lr=c.optimizer.param_groups[0]['lr'],
                                              momentum=c.conf['momentum'])
            optimizer_back = torch.optim.SGD(c.local_back.parameters(), lr=c.optimizer.param_groups[0]['lr'],
                                             momentum=c.conf['momentum'])
            optimizer_center = torch.optim.SGD(server.center.parameters(), lr=server.conf['lr'],
                                               momentum=server.conf['momentum'])

            c.local_front.train()
            c.local_back.train()
            server.center.train()

            for _ in range(conf["local_epochs"]["General"]):
                for batch_id, batch in enumerate(c.train_loader):
                    data, target = batch
                    data, target = data.to(c.device), target.to(c.device)

                    optimizer_front.zero_grad()
                    optimizer_center.zero_grad()
                    optimizer_back.zero_grad()

                    # === [核心修改] 完整模拟拆分学习的四次通信交互 ===

                    # 1. 前向传播 part 1 (客户端)
                    output_front = c.local_front(data)

                    # 通信 1 (上行): 客户端发送 output_front
                    smashed_data_to_server = output_front.detach().requires_grad_(True)
                    round_upload_interaction_bytes += tools.get_size_in_bytes(smashed_data_to_server)

                    # 2. 前向传播 part 2 (服务器)
                    server_train_start_time = time.time()
                    output_center = server.center(smashed_data_to_server)

                    # 通信 2 (下行): 服务器发送 output_center
                    smashed_data_to_client = output_center.detach().requires_grad_(True)
                    round_download_interaction_bytes += tools.get_size_in_bytes(smashed_data_to_client)

                    # 3. 前向传播 part 3 & 计算Loss (客户端)
                    output_back = c.local_back(smashed_data_to_client)
                    loss = F.cross_entropy(output_back, target)

                    # 4. 反向传播 part 1 (客户端)
                    loss.backward()  # 这会计算出 smashed_data_to_client.grad

                    # 通信 3 (上行): 客户端发送 smashed_data_to_client 的梯度
                    grad_to_server = smashed_data_to_client.grad
                    round_upload_interaction_bytes += tools.get_size_in_bytes(grad_to_server)

                    # 5. 反向传播 part 2 (服务器)
                    output_center.backward(grad_to_server)  # 使用来自客户端的梯度继续反向传播
                    server_computation_time += time.time() - server_train_start_time

                    # 通信 4 (下行): 服务器发送 smashed_data_to_server 的梯度
                    grad_to_client = smashed_data_to_server.grad
                    round_download_interaction_bytes += tools.get_size_in_bytes(grad_to_client)

                    # 6. 反向传播 part 3 (客户端)
                    output_front.backward(grad_to_client)

                    # 7. 更新所有模型
                    optimizer_back.step()
                    optimizer_center.step()
                    optimizer_front.step()

            # 计算【模型参数】的上行流量
            local_front_state = copy.deepcopy(c.local_front.state_dict())
            local_back_state = copy.deepcopy(c.local_back.state_dict())
            round_model_upload_bytes += tools.get_size_in_bytes(local_front_state) + tools.get_size_in_bytes(local_back_state)

            w_locals_front.append(local_front_state)
            w_locals_back.append(local_back_state)
            client_kd_scores_for_agg.append(c.kd)

        print("Step 4: Global Aggregating...")
        if w_locals_front:
            total_kd = sum(client_kd_scores_for_agg)
            aggregation_weights = [kd / total_kd for kd in client_kd_scores_for_agg] if total_kd > 0 else [1 / len(
                client_kd_scores_for_agg)] * len(client_kd_scores_for_agg)
            w_glob_front = server.aggregation(w_locals_front, aggregation_weights)
            fedserver.global_front.load_state_dict(w_glob_front)
            w_glob_back = server.aggregation(w_locals_back, aggregation_weights)
            fedserver.global_back.load_state_dict(w_glob_back)
            print("Server finished model aggregation.")

        # 累计总通信开销
        total_upload_cost_mb += (round_model_upload_bytes + round_upload_interaction_bytes) / (1024 * 1024)
        total_download_cost_mb += (round_model_download_bytes + round_download_interaction_bytes) / (1024 * 1024)

        avg_round_gflops = tools.calculate_average_flops(selected_clients, server, conf, type="FCSL_v2_time")
        total_round_gflops += avg_round_gflops
        print(f"  Computation: Average Client GFLOPs = {avg_round_gflops:.2f}")
        round_time_cost = max(c.ct for c in selected_clients) if selected_clients else 0.0
        total_simulated_time += round_time_cost


        # 全局模型评估
        fedserver.global_front.eval()
        fedserver.global_back.eval()
        server.center.eval()
        total_loss, correct, dataset_size = 0.0, 0, 0
        with torch.no_grad():
            for batch_id, batch in enumerate(test_loader):
                data, target = batch
                data, target = data.to(fedserver.device), target.to(fedserver.device)
                dataset_size += data.size()[0]
                output_front_eval = fedserver.global_front(data)
                output_center_eval = server.center(output_front_eval)
                output_back_eval = fedserver.global_back(output_center_eval)
                loss = F.cross_entropy(output_back_eval, target, reduction='sum').item()
                pred = output_back_eval.data.max(1)[1]
                total_loss += loss
                correct += pred.eq(target).sum().item()
        acc = 100.0 * (correct / dataset_size)
        total_l = total_loss / dataset_size
        distill_acc.append(acc)

        # 重新组织打印和日志记录，以反映新的、更详细的通信分类
        round_total_upload_mb = (round_model_upload_bytes + round_upload_interaction_bytes) / (1024 * 1024)
        round_total_download_mb = (round_model_download_bytes + round_download_interaction_bytes) / (1024 * 1024)

        print(f"  Communication (Epoch {e}):")
        print(f"    - Interaction (Upload):   {round_upload_interaction_bytes / (1024 * 1024):.2f} MB (Smashed Data & Center's Grad)")
        print(f"    - Interaction (Download): {round_download_interaction_bytes / (1024 * 1024):.2f} MB (Center's Output & Front's Grad)")
        print(f"    - Model Parameters (Upload):   {round_model_upload_bytes / (1024 * 1024):.2f} MB")
        print(f"    - Model Parameters (Download): {round_model_download_bytes / (1024 * 1024):.2f} MB")
        print(f"  Communication: Total:{(total_upload_cost_mb + total_download_cost_mb):.2f} MB ,  Upload={total_upload_cost_mb:.2f} MB, Download={total_download_cost_mb:.2f} MB")
        print(f"  Time Elapsed: {total_simulated_time:.2f}, acc: {acc:.2f}, loss: {total_l:.4f}")
        print(f"  Client GFLOPs : {total_round_gflops:.2f}\n")

        if e in [19, 49, 99, 149, 199]:
            save_dir = "saved_models"
            os.makedirs(save_dir, exist_ok=True)
            # 保存全局front模型
            front_path = os.path.join(save_dir, f"FCSL_v2_front_{e}.pth")
            torch.save(fedserver.global_front.state_dict(), front_path)
            # 保存全局center模型
            center_path = os.path.join(save_dir, f"FCSL_v2_center_{e}.pth")
            torch.save(server.center.state_dict(), center_path)
            # 保存全局back模型
            back_path = os.path.join(save_dir, f"FCSL_v2_back_{e}.pth")
            torch.save(fedserver.global_back.state_dict(), back_path)

    print("Training finished. Final accuracy:", distill_acc[-1])