import os
import shutil
import random
from datetime import datetime
import hashlib
import cv2
import numpy as np
import pandas as pd
import albumentations as A
from ultralytics import YOLO

def calculate_file_hash(file_path, block_size=65536):
    """计算文件MD5哈希值"""
    hasher = hashlib.md5()
    try:
        with open(file_path, 'rb') as f:
            while chunk := f.read(block_size):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception:
        return None

def remove_duplicate_exact(train_dir):
    """MD5 精确去重"""
    print(f"\n🔍 启动 MD5 精确去重...")
    total_deleted = 0
    hash_map = {}
    
    for class_name in os.listdir(train_dir):
        class_path = os.path.join(train_dir, class_name)
        if not os.path.isdir(class_path): continue
        
        files = sorted([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        for img_name in files:
            img_path = os.path.join(class_path, img_name)
            file_hash = calculate_file_hash(img_path)
            if file_hash is None: continue
            
            if file_hash in hash_map:
                print(f"🗑️  删除重复: {img_name}")
                try:
                    os.remove(img_path)
                    total_deleted += 1
                except: pass
            else:
                hash_map[file_hash] = img_path
    
    print(f"✅ 去重结束：共删除 {total_deleted} 张")

def augment_dataset_offline(train_dir):
    """离线增强：生成动态模糊副本"""
    print("\n🎨 正在生成模拟病人运动的MRI图像(动态模糊)...")
    
    # blur_limit 设为奇数 (15, 31) 可避免 UserWarning
    transform = A.Compose([
        A.MotionBlur(blur_limit=(15, 31), p=1.0),
    ])

    aug_count = 0
    
    for root, dirs, files in os.walk(train_dir):
        for file in files:
            # 排除非图片和已经是增强过的图片
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')) and "_aug_" not in file:
                file_name, ext = os.path.splitext(file)
                expected_aug_path = os.path.join(root, f"{file_name}_aug_mri{ext}")
                
                if os.path.exists(expected_aug_path): continue 

                img_path = os.path.join(root, file)
                try:
                    image = cv2.imread(img_path)
                    if image is None: continue
                    augmented = transform(image=image)['image']
                    cv2.imwrite(expected_aug_path, augmented)
                    aug_count += 1
                except: pass

    if aug_count > 0:
        print(f"✅ 增强完成：新生成 {aug_count} 张模糊图像")
    else:
        print("ℹ️  未生成新图像(可能已生成)")

def create_validation_split(train_dir, valid_dir, split_ratio=0.3):
    """从训练集分出验证集"""
    if os.path.exists(valid_dir):
        # 如果验证集不为空，跳过分离
        if any(os.scandir(valid_dir)):
            print("✅ 验证集已存在，跳过分离步骤")
            return
        else:
            shutil.rmtree(valid_dir)
    
    os.makedirs(valid_dir, exist_ok=True)
    
    total_moved = 0
    print("\n🔄 验证集不存在，正在从训练集中分离30%作为验证集...")

    for class_name in os.listdir(train_dir):
        if not os.path.isdir(os.path.join(train_dir, class_name)):
            continue
            
        train_class_dir = os.path.join(train_dir, class_name)
        valid_class_dir = os.path.join(valid_dir, class_name)
        os.makedirs(valid_class_dir, exist_ok=True)
        
        # 只筛选原图（不含_aug_）进行移动，防止数据泄露
        images = [f for f in os.listdir(train_class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')) 
                 and "_aug_" not in f]
        
        random.shuffle(images)
        split_point = int(len(images) * split_ratio)
        
        for img in images[:split_point]:
            shutil.move(
                os.path.join(train_class_dir, img),
                os.path.join(valid_class_dir, img)
            )
            total_moved += 1
        
        print(f"📁 {class_name}: 训练集 {len(images)-split_point} 张, 验证集 {split_point} 张")
    
    print(f"✅ 总共分离了 {total_moved} 张图像到验证集")


def rename_and_cleanup_models(results_save_dir, final_accuracy):
    """重命名模型文件并清理，只保留最佳模型"""
    weights_dir = os.path.join(results_save_dir, 'weights')
    if not os.path.exists(weights_dir):
        print("❌ weights文件夹不存在")
        return
    
    # 文件命名前缀
    NEW_PREFIX = "Top1-"

    accuracy_str = f"{final_accuracy:.2f}%".replace('.', '_')
    best_pt = os.path.join(weights_dir, 'best.pt')
    
    if not os.path.exists(best_pt):
        # 容错处理：如果还没生成best.pt
        print("⚠️ 找不到best.pt文件")
        return
    
    new_best_name = f"{NEW_PREFIX}{accuracy_str}.pt"
    new_best_path = os.path.join(weights_dir, new_best_name)
    
    try:
        existing_best_files = [f for f in os.listdir(weights_dir) 
                               if f.startswith(NEW_PREFIX) and f.endswith('.pt')]
        should_update_best = True
        
        if existing_best_files:
            for old_best in existing_best_files:
                old_acc_str = old_best.replace(NEW_PREFIX, '').replace('.pt', '').replace('_', '.')
                try:
                    old_acc = float(old_acc_str.replace('%', ''))
                    if final_accuracy <= old_acc:
                        print(f"ℹ️  当前模型准确率({final_accuracy:.2f}%)不如现有best模型({old_acc:.2f}%)，保留现有best模型")
                        should_update_best = False
                        break
                    else:
                        os.remove(os.path.join(weights_dir, old_best))
                        print(f"🔄 删除旧的best模型: {old_best} (准确率: {old_acc:.2f}%)")
                except ValueError:
                    os.remove(os.path.join(weights_dir, old_best))
        
        if should_update_best:
            shutil.move(best_pt, new_best_path)
            print(f"✅ 保留最佳模型: {new_best_name}")
        else:
            if os.path.exists(best_pt): os.remove(best_pt)
        
        # 删除其他文件
        for file in os.listdir(weights_dir):
            if file.endswith('.pt') and file != new_best_name:
                try:
                    os.remove(os.path.join(weights_dir, file))
                    print(f"🗑️  删除模型文件: {file}")
                except: pass
        
        remaining_models = [f for f in os.listdir(weights_dir) if f.endswith('.pt')]
        print(f"🎯 最终保留模型: {remaining_models[0] if remaining_models else '无'}")
        print(f"📁 weights文件夹中的模型文件数量: {len(remaining_models)}")
        
    except Exception as e:
        print(f"❌ 模型文件处理失败: {e}")


def analyze_overfitting(results_save_dir):
    """过拟合分析核心函数"""
    results_csv = os.path.join(results_save_dir, 'results.csv')
    if not os.path.exists(results_csv):
        print("⚠️  未找到训练指标文件（results.csv），无法分析过拟合")
        return
    
    try:
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        
        train_loss_col = 'train/loss' if 'train/loss' in df.columns else None
        val_loss_col = 'val/loss' if 'val/loss' in df.columns else None
        
        if not train_loss_col or not val_loss_col:
            return
        
        last_n = df.tail(5)
        avg_train_loss = last_n[train_loss_col].mean()
        avg_val_loss = last_n[val_loss_col].mean()
        loss_gap = avg_val_loss - avg_train_loss
        
        print("\n" + "="*60)
        print(f"📊 过拟合风险评估（基于最后5轮损失）")
        print("-"*60)
        print(f"训练损失均值: {avg_train_loss:.4f}")
        print(f"验证损失均值: {avg_val_loss:.4f}")
        print(f"损失差距（验证-训练）: {loss_gap:.4f}")
        print("-"*60)
        
        if loss_gap < 0.1:
            print("✅ 低风险：训练/验证损失接近，过拟合风险极低")
        elif 0.1 <= loss_gap < 0.5:
            print("⚠️  中等风险：验证损失略高于训练损失")
        else:
            print("❌ 高风险：验证损失远高于训练损失，存在明显过拟合")
        print("="*60 + "\n")
    
    except Exception as e:
        print(f"⚠️  过拟合分析失败：{str(e)}")


def main():
    print("=== YOLOv8 阿尔茨海默症MRI图像分类训练 ===\n")
    random.seed(42)
    
    # 获取数据集路径
    dataset_root = input("📂 请输入数据集路径: ").strip()
    if not dataset_root:
        print("❌ 路径不能为空")
        return
    
    if not os.path.exists(os.path.join(dataset_root, 'train')):
        print("❌ 找不到 train 文件夹")
        return
    
    # 检查并显示数据集信息
    train_dir = os.path.join(dataset_root, 'train')
    class_names = [f for f in os.listdir(train_dir) 
                   if os.path.isdir(os.path.join(train_dir, f))]
    class_names.sort()
    
    print(f"🧠 检测到 {len(class_names)} 个阿尔茨海默症程度类别:")
    total_images = 0
    for class_name in class_names:
        class_dir = os.path.join(train_dir, class_name)
        images = [f for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        print(f"   📋 {class_name}: {len(images)} 张MRI图像")
        total_images += len(images)
    
    print(f"📊 训练集总计: {total_images} 张640×640 MRI图像")

    # 1. 插入去重询问
    dedup = input("\n❓ 是否执行 MD5 完全去重? (y/N) [默认N]: ").strip().lower()
    if dedup in ['y', 'yes', '是']:
        remove_duplicate_exact(train_dir)

    # 2. 验证集划分 (必须在增强之前!)
    valid_dir = os.path.join(dataset_root, 'valid')
    create_validation_split(train_dir, valid_dir)
    
    # 3. 自动执行离线增强
    augment_dataset_offline(train_dir)
    
    # 训练参数设置
    print("\n⚙️  训练参数配置:")
    model_size = input("🤖 模型大小 [n(最快)/s(推荐)/m/l/x(最准), 默认s]: ").strip() or 's'
    epochs = int(input("🔄 训练轮数 [默认50]: ").strip() or '50')
    
    print("🎛️  批次大小选择 (根据您的RTX 3060 6GB显存):")
    print("   8  - 保守模式 (推荐，避免显存不足)")
    print("   12 - 平衡模式") 
    print("   16 - 性能模式 (可能显存不足)")
    batch = int(input("选择批次大小 [默认8]: ").strip() or '8')
    
    print(f"\n🚀 开始训练配置:")
    print(f"   📱 模型: YOLOv8{model_size}-cls")
    print(f"   🔄 轮数: {epochs} 轮")
    print(f"   📦 批次: {batch} 张/批")
    print(f"   🖼️  图像: 640×640 像素")
    print(f"   🎯 类别: {len(class_names)} 个阿尔茨海默症程度")
    
    if input("\n确认开始训练? [y/N]: ").lower() not in ['y', 'yes', '是']:
        print("❌ 训练已取消")
        return
    
    # YOLOv8 训练
    try:
        # 强制指定YOLOv8模型文件名
        model_name = f'yolov8{model_size}-cls.pt'
        print(f"\n🤖 正在加载模型：{model_name}...")
        
        # 显式检查模型文件
        if not os.path.exists(model_name):
            print(f"📥 首次使用，正在下载 {model_name}...")
        
        model = YOLO(model_name)
        
        print(f"✅ 成功加载模型: {model_name}")
        print("🚀 开始训练 - YOLOv8 阿尔茨海默症MRI图像分类")
        print("=" * 60)
        
        results = model.train(
            data=dataset_root,
            epochs=epochs,
            batch=batch,
            imgsz=640,  # 固定640
            project='results',
            name=f'YOLOv8{model_size}-cls-{datetime.now().strftime("%m%d-%H%M")}',
            plots=True,
            val=True,
            patience=5,
            save_period=-1,
            workers=4,
            device=0,
            cache=False,
            amp=True,
            #训练增强
            # augment=True,
            fliplr=0.5,      # 水平翻转
            degrees=15.0,    # 旋转15度
            shear=2.5,       # 剪切2.5度
            scale=0.2,       # 缩放
            translate=0.1,   # 平移
            
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.1 # 关闭色调，保留微弱亮度
        )
        
        print("=" * 60)
        print("🎉 训练完成！阿尔茨海默症MRI分类模型训练成功！")
        print(f"📁 训练结果保存在: {results.save_dir}")
        
        # 获取最终准确率
        final_accuracy = 0
        try:
            if hasattr(results, 'top1'):
                 final_accuracy = float(results.top1) * 100
            else:
                # 尝试从 CSV 读取
                results_csv = os.path.join(results.save_dir, 'results.csv')
                if os.path.exists(results_csv):
                    df = pd.read_csv(results_csv)
                    df.columns = [c.strip() for c in df.columns]
                    
                    if 'val/accuracy_top1' in df.columns:
                        final_accuracy = df['val/accuracy_top1'].max() * 100
                    elif 'metrics/accuracy_top1' in df.columns:
                        final_accuracy = df['metrics/accuracy_top1'].max() * 100
            
            print(f"🎯 最终验证准确率: {final_accuracy:.2f}%")
            
            # 重命名并清理模型文件
            rename_and_cleanup_models(results.save_dir, final_accuracy)
            
            # 自动执行过拟合分析
            analyze_overfitting(results.save_dir)
            
        except Exception as e:
            print(f"⚠️  获取准确率或后处理失败: {e}")
            # 即使失败也尝试简单的收尾
            analyze_overfitting(results.save_dir)
        
        print(f"📈 训练图表和指标: {results.save_dir}/")
        print(f"🔖 使用的模型: {model_name}")
        
    except ImportError:
        print("❌ 请先安装 ultralytics: pip install ultralytics")
    except RuntimeError as e:
        if "CUDA error: out of memory" in str(e):
            print("❌ GPU显存不足！建议:")
            print("   🔧 重新运行，选择批次大小为 4 或 6")
            print("   💾 或者选择更小的模型 (yolo8n)")
            print("   🖥️  或者在代码中添加 device='cpu' 使用CPU训练")
        else:
            print(f"❌ 训练过程中出现错误: {e}")
    except Exception as e:
        print(f"❌ 训练失败: {e}")


if __name__ == "__main__":
    main()