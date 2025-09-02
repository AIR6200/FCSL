import argparse
import json

# 1. 设置参数解析器
# 将所有参数的默认值设为 None，这样我们就能判断用户是否在命令行中指定了该参数
parser = argparse.ArgumentParser(description='FCSL Configuration Updater')
parser.add_argument('-c', '--conf', dest='conf', required=True, help="Path to the configuration file.")
parser.add_argument('-dt', '--data_type', dest='dt', type=str, default=None)
parser.add_argument('-nd', '--num_dataclasses', dest='nd', type=int, default=None)
parser.add_argument('-tp', '--type', dest='tp', type=str, default=None)
parser.add_argument('-db', '--dirichlet_beta', dest='db', type=float, default=None)
parser.add_argument('-ge', '--global_epochs', dest='ge', type=int, default=None)
parser.add_argument('-le', '--local_epochs', dest='le', type=int, default=None)
parser.add_argument('-nu', '--num_users', dest='nu', type=int, default=None)
parser.add_argument('-sd', '--seed', dest='sd', type=int, default=None)
parser.add_argument('-fr', '--framework', dest='fr', type=str, default=None)

args = parser.parse_args()

# 2. 读取现有的配置文件
with open(args.conf, 'r') as f:
    conf = json.load(f)

# 3. 检查并只更新被明确指定的参数
# 如果命令行中提供了某个参数 (即 args.param 不是 None)，则更新 conf 字典
if args.dt is not None:
    conf["type"] = args.dt
    print(f"Updating 'type' to: {args.dt}")

if args.nd is not None:
    conf["num_dataclasses"] = args.nd
    print(f"Updating 'num_dataclasses' to: {args.nd}")

if args.tp is not None:
    conf["non_iid"]["type"] = args.tp
    print(f"Updating 'non_iid.type' to: {args.tp}")

if args.db is not None:
    conf["non_iid"]["dirichlet_beta"] = args.db
    print(f"Updating 'non_iid.dirichlet_beta' to: {args.db}")


if args.ge is not None:
    conf["global_epochs"] = args.ge
    print(f"Updating 'global_epochs' to: {args.ge}")

if args.le is not None:
    conf["local_epochs"] = args.le
    print(f"Updating 'local_epochs' to: {args.le}")

if args.nu is not None:
    conf["num_users"] = args.nu
    print(f"Updating 'num_users' to: {args.nu}")

if args.sd is not None:
    conf["seed"] = args.sd
    print(f"Updating 'seed' to: {args.sd}")

if args.sd is not None:
    conf["framework"] = args.fr
    print(f"Updating 'framework' to: {args.fr}")

# 4. 将更新后的配置写回文件
with open(args.conf, 'w') as f:
    json.dump(conf, f, indent=4) # 使用 indent=4 格式化输出，方便阅读

print(f"\nConfiguration file '{args.conf}' has been updated.")