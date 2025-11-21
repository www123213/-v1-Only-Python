import os
import shutil
import random
import yaml
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
import torchvision.models as models
from PIL import Image
import matplotlib.pyplot as plt


# ... (create_validation_from_train, create_yolov5_yaml, get_class_names, setup_classification_dataset, download_yolov5_model 函数保持不变)
def create_validation_from_train(train_dir, valid_dir, split_ratio=0.15):
    """
    从分类训练集中分出验证集
    train_dir: 训练集目录，包含各个类别子文件夹
    valid_dir: 验证集目录
    split_ratio: 验证集比例
    """
    if os.path.exists(valid_dir):
        shutil.rmtree(valid_dir)
    os.makedirs(valid_dir)
    
    # 获取所有类别文件夹
    class_folders = [f for f in os.listdir(train_dir) 
                    if os.path.isdir(os.path.join(train_dir, f))]
    
    print(f"发现类别: {class_folders}")
    
    total_moved = 0
    for class_name in class_folders:
        train_class_dir = os.path.join(train_dir, class_name)
        valid_class_dir = os.path.join(valid_dir, class_name)
        
        # 创建验证集类别目录
        os.makedirs(valid_class_dir, exist_ok=True)
        
        # 获取该类别的所有图片
        images = [f for f in os.listdir(train_class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        # 随机选择验证集图片
        random.shuffle(images)
        split_point = int(len(images) * split_ratio)
        valid_images = images[:split_point]
        
        print(f"类别 '{class_name}': 训练集{len(images)-split_point}张, 验证集{split_point}张")
        
        # 移动图片到验证集
        for img in valid_images:
            src = os.path.join(train_class_dir, img)
            dst = os.path.join(valid_class_dir, img)
            shutil.move(src, dst)
            total_moved += 1
    
    print(f"总共移动了 {total_moved} 张图片到验证集")

def create_yolov5_yaml(dataset_root, class_names):
    """
    创建YOLOv5分类任务的YAML配置文件
    """
    config = {
        'path': os.path.abspath(dataset_root),
        'train': 'train',
        'val': 'valid',
        'test': 'test',
        'nc': len(class_names),
        'names': class_names  # YOLOv5分类使用列表格式
    }
    
    yaml_path = os.path.join(dataset_root, 'alzheimer_yolov5.yaml')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"YOLOv5配置文件已创建: {yaml_path}")
    return yaml_path

def get_class_names(train_dir):
    """
    从训练集目录获取类别名称
    """
    class_names = [f for f in os.listdir(train_dir) 
                  if os.path.isdir(os.path.join(train_dir, f))]
    class_names.sort()  # 排序以确保一致性
    return class_names

def setup_classification_dataset(dataset_root):
    """
    设置分类数据集
    """
    train_dir = os.path.join(dataset_root, 'train')
    valid_dir = os.path.join(dataset_root, 'valid')
    test_dir = os.path.join(dataset_root, 'test')
    
    # 检查训练集目录
    if not os.path.exists(train_dir):
        print(f"错误: 找不到训练集目录 {train_dir}")
        return None, None
    
    # 获取类别名称
    class_names = get_class_names(train_dir)
    if not class_names:
        print("错误: 训练集中没有找到类别文件夹")
        return None, None
    
    print(f"检测到 {len(class_names)} 个类别: {class_names}")
    
    # 检查图片数量
    total_images = 0
    for class_name in class_names:
        class_dir = os.path.join(train_dir, class_name)
        images = [f for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        print(f"  {class_name}: {len(images)} 张图片")
        total_images += len(images)
    
    print(f"训练集总图片数: {total_images}")
    
    # 如果验证集不存在，从训练集分割
    if not os.path.exists(valid_dir):
        print("\n验证集不存在，从训练集中分割...")
        create_validation_from_train(train_dir, valid_dir)
    else:
        print("验证集已存在，跳过分割")
    
    # 检查测试集
    if os.path.exists(test_dir):
        test_images = 0
        for class_name in class_names:
            test_class_dir = os.path.join(test_dir, class_name)
            if os.path.exists(test_class_dir):
                images = [f for f in os.listdir(test_class_dir) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                test_images += len(images)
        print(f"测试集图片数: {test_images}")
    
    # 创建配置文件
    yaml_path = create_yolov5_yaml(dataset_root, class_names)
    return yaml_path, class_names

def download_yolov5_model(model_size='s'):
    """
    下载YOLOv5预训练模型（本地文件，避免网络问题）
    """
    model_files = {
        'n': 'yolov5n.pt',
        's': 'yolov5s.pt',  
        'm': 'yolov5m.pt',
        'l': 'yolov5l.pt',
        'x': 'yolov5x.pt'
    }
    
    model_file = model_files.get(model_size, 'yolov5s.pt')
    
    # 如果模型文件不存在，创建一个简单的随机初始化模型
    if not os.path.exists(model_file):
        print(f"本地没有找到 {model_file}，将使用随机初始化模型")
        print("建议手动下载预训练模型以获得更好效果")
    
    return model_file


def train_yolov5_classification(yaml_path, class_names, model_size='s', epochs=100, batch_size=32, img_size=640):
    """
    使用YOLOv5训练分类模型
    """
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms, datasets
        import torchvision.models as models
        from PIL import Image
        import matplotlib.pyplot as plt
    except ImportError:
        print("错误: 请先安装必要的库")
        print("运行命令: pip install torch torchvision matplotlib pillow")
        return None

    print(f"\n=== YOLOv5分类训练配置 ===")
    print(f"数据集路径: {os.path.dirname(yaml_path)}")
    print(f"类别数量: {len(class_names)}")
    print(f"类别列表: {class_names}")
    print(f"模型大小: {model_size}")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    print(f"图片尺寸: {img_size}×{img_size}")
    
    # 数据路径
    dataset_root = os.path.dirname(yaml_path)
    train_dir = os.path.join(dataset_root, 'train')
    valid_dir = os.path.join(dataset_root, 'valid')
    
    # 数据预处理
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载数据集
    print("\n=== 加载数据集 ===")
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(valid_dir, transform=val_transforms)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")
    print(f"类别映射: {train_dataset.class_to_idx}")
    
    # 创建模型（使用ResNet作为backbone）
    print("\n=== 创建模型 ===")
    if model_size == 'n':
        model = models.resnet18(pretrained=True)
    elif model_size == 's':
        model = models.resnet34(pretrained=True)
    elif model_size == 'm':
        model = models.resnet50(pretrained=True)
    elif model_size == 'l':
        model = models.resnet101(pretrained=True)
    else:
        model = models.resnet152(pretrained=True)
    
    # 修改最后一层以适应我们的类别数
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(class_names))
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"使用设备: {device}")
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    # 训练历史记录
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    best_val_acc = 0.0
    best_model_path = "" # 初始化为空字符串
    
    # 创建保存权重的目录
    weights_dir = os.path.join('runs', 'classify', 'alzheimer_yolov5', 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    print(f"\n=== 开始训练 ===")
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Batch [{batch_idx}/{len(train_loader)}], '
                      f'Loss: {loss.item():.4f}')
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct_predictions / total_samples
        
        # 验证阶段
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_running_loss / len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        # 记录历史
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # 打印结果
        print(f'Epoch [{epoch+1}/{epochs}]:')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            # 如果有旧的最佳模型，先删除
            if best_model_path and os.path.exists(best_model_path):
                os.remove(best_model_path)
                
            best_val_acc = val_acc
            # 新的最佳模型文件名
            new_best_model_filename = f'best-{val_acc:.2f}.pt'
            best_model_path = os.path.join(weights_dir, new_best_model_filename)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_names': class_names,
                'class_to_idx': train_dataset.class_to_idx,
                'model_size': model_size
            }, best_model_path)
            print(f'  💾 保存新的最佳模型: {new_best_model_filename} (Val Acc: {val_acc:.2f}%)')
        
        scheduler.step()
        print('-' * 60)
    
    # 保存最终模型
    from datetime import datetime
    current_date = datetime.now().strftime('%Y-%m-%d')
    final_model_filename = f'{current_date}-{val_accs[-1]:.2f}.pt'
    final_model_path = os.path.join(weights_dir, final_model_filename)
    torch.save({
        'epoch': epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_accs[-1],
        'class_names': class_names,
        'class_to_idx': train_dataset.class_to_idx,
        'model_size': model_size
    }, final_model_path)
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Val Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join('runs', 'classify', 'alzheimer_yolov5', 'training_curves.png'))
    plt.show()
    
    print(f"\n=== 训练完成 ===")
    if best_model_path:
        print(f"✅ 最佳模型: {best_model_path}")
    else:
        print("✅ 未生成新的最佳模型。")
    print(f"📊 最终模型: {final_model_path}")
    print(f"🏆 最佳验证准确率: {best_val_acc:.2f}%")
    print(f"📈 训练曲线: runs/classify/alzheimer_yolov5/training_curves.png")
    
    return {
        'best_model_path': best_model_path,
        'final_model_path': final_model_path,
        'best_val_acc': best_val_acc,
        'train_history': {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accs': train_accs,
            'val_accs': val_accs
        }
    }


# ... (main 函数保持不变)
def main():
    print("=== 阿尔茨海默病MRI图像分类模型训练 (YOLOv5风格) ===\n")
    
    # 设置随机种子
    random.seed(42)
    torch.manual_seed(42)
    
    # 获取数据集路径
    while True:
        dataset_root = input("请输入数据集根目录路径 (包含train和test文件夹): ").strip()
        
        if not dataset_root:
            print("路径不能为空，请重新输入")
            continue
            
        if not os.path.exists(dataset_root):
            print(f"路径不存在: {dataset_root}")
            print("请检查路径是否正确")
            continue
            
        # 检查是否包含train文件夹
        train_path = os.path.join(dataset_root, 'train')
        if not os.path.exists(train_path):
            print(f"在 {dataset_root} 中找不到train文件夹")
            print("请确保数据集结构为:")
            print("dataset_root/")
            print("├── train/")
            print("│   ├── Mild Impairment/")
            print("│   ├── Moderate Impairment/")
            print("│   ├── No Impairment/")
            print("│   └── Very Mild Impairment/")
            print("└── test/")
            continue
            
        break
    
    print(f"✅ 数据集路径: {dataset_root}")
    
    # 选择模型大小
    print("\n请选择模型大小:")
    print("n - nano (ResNet18, 最快，精度较低)")
    print("s - small (ResNet34, 推荐，速度和精度平衡)")  
    print("m - medium (ResNet50, 较慢，精度较高)")
    print("l - large (ResNet101, 慢，高精度)")
    print("x - extra large (ResNet152, 最慢，最高精度)")
    
    model_size = input("请选择模型大小 [s]: ").strip().lower()
    if not model_size or model_size not in ['n', 's', 'm', 'l', 'x']:
        model_size = 's'
    
    # 训练轮数
    while True:
        epochs_input = input("请输入训练轮数 [50]: ").strip()
        if not epochs_input:
            epochs = 50
            break
        try:
            epochs = int(epochs_input)
            if epochs <= 0:
                print("训练轮数必须大于0")
                continue
            break
        except ValueError:
            print("请输入有效的数字")
    
    # 批次大小
    while True:
        batch_input = input("请输入批次大小 [16]: ").strip()
        if not batch_input:
            batch_size = 16
            break
        try:
            batch_size = int(batch_input)
            if batch_size <= 0:
                print("批次大小必须大于0")
                continue
            break
        except ValueError:
            print("请输入有效的数字")
    
    # 图片大小固定为640
    img_size = 640
    
    print(f"\n=== 配置确认 ===")
    print(f"数据集: {dataset_root}")
    print(f"模型大小: {model_size}")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    print(f"图片大小: {img_size}×{img_size} (固定尺寸)")
    
    # 确认开始训练
    confirm = input("\n确认开始训练? [y/N]: ").strip().lower()
    if confirm not in ['y', 'yes', '是']:
        print("❌ 训练已取消")
        return
    
    print("\n=== 准备数据集 ===")
    yaml_path, class_names = setup_classification_dataset(dataset_root)
    
    if yaml_path is None:
        print("❌ 数据集准备失败!")
        return
    
    print("\n=== 开始模型训练 ===")
    results = train_yolov5_classification(yaml_path, class_names, model_size, epochs, batch_size, img_size)
    
    if results:
        print("\n🎉 训练成功完成!")
        print("\n📋 后续步骤:")
        print("1. 查看训练结果图表: runs/classify/alzheimer_yolov5/training_curves.png")
        print("2. 使用最佳模型进行推理: runs/classify/alzheimer_yolov5/weights/best.pt")
        print("3. 运行推理脚本测试模型效果")
    else:
        print("\n❌ 训练失败，请检查错误信息")

if __name__ == "__main__":
    main()
