import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import os
import cv2
import datetime

class AlzheimerDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("阿尔茨海默病检测系统")
        self.root.geometry("1000x700")
        self.root.resizable(True, True)
        
        # 模型相关
        self.model_path = None
        self.model = None
        
        # 类别名称（默认，会从模型中更新）
        self.class_names = [
            'Mild Impairment',
            'Moderate Impairment', 
            'No Impairment',
            'Very Mild Impairment'
        ]
        
        # 中文映射
        self.class_names_zh = {
            'Mild Impairment': '轻度认知障碍',
            'Moderate Impairment': '中度认知障碍',
            'No Impairment': '无认知障碍',
            'Very Mild Impairment': '极轻度认知障碍'
        }
        
        # 当前图片路径
        self.current_image_path = None
        
        # 创建UI组件
        self.create_widgets()
        
    def create_widgets(self):
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # 标题
        title_label = ttk.Label(main_frame, text="阿尔茨海默病MRI图像检测系统 (YOLOv8)", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # 模型选择区域
        model_frame = ttk.LabelFrame(main_frame, text="模型设置", padding="10")
        model_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        model_frame.columnconfigure(1, weight=1)
        
        ttk.Button(model_frame, text="选择YOLOv8模型文件 (.pt)", 
                  command=self.load_model, width=25).grid(row=0, column=0, padx=(0, 10))
        
        self.model_label = ttk.Label(model_frame, text="未选择模型", 
                                    foreground="red", font=('Arial', 9))
        self.model_label.grid(row=0, column=1, sticky=tk.W)
        
        # 检测控制区域
        control_frame = ttk.LabelFrame(main_frame, text="检测控制", padding="10")
        control_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Button(control_frame, text="选择图片", command=self.select_image, 
                  width=15).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(control_frame, text="开始检测", command=self.predict_image, 
                  width=15).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(control_frame, text="清空结果", command=self.clear_results, 
                  width=15).grid(row=0, column=2, padx=(0, 10))
        
        # 主显示区域
        display_frame = ttk.Frame(main_frame)
        display_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        display_frame.columnconfigure(0, weight=1)
        display_frame.columnconfigure(1, weight=1)
        display_frame.rowconfigure(0, weight=1)
        
        # 图片显示区域
        self.image_frame = ttk.LabelFrame(display_frame, text="MRI图像 (640×640)")
        self.image_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        self.image_frame.columnconfigure(0, weight=1)
        self.image_frame.rowconfigure(0, weight=1)
        
        # 创建Canvas用于图片显示
        self.canvas = tk.Canvas(self.image_frame, bg='white', width=400, height=400)
        self.canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=10, pady=10)
        
        # 添加提示文本
        self.canvas.create_text(200, 200, text="请选择MRI图像\n支持格式: JPG, PNG, BMP", 
                               font=('Arial', 12), fill='gray')
        
        # 结果显示区域
        self.result_frame = ttk.LabelFrame(display_frame, text="检测结果")
        self.result_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))
        self.result_frame.columnconfigure(0, weight=1)
        self.result_frame.rowconfigure(0, weight=1)
        
        # 结果文本框
        result_container = ttk.Frame(self.result_frame)
        result_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        result_container.columnconfigure(0, weight=1)
        result_container.rowconfigure(0, weight=1)
        
        self.result_text = tk.Text(result_container, wrap=tk.WORD, font=('Arial', 10))
        scrollbar_y = ttk.Scrollbar(result_container, orient="vertical", command=self.result_text.yview)
        scrollbar_x = ttk.Scrollbar(result_container, orient="horizontal", command=self.result_text.xview)
        
        self.result_text.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)
        
        self.result_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar_y.grid(row=0, column=1, sticky=(tk.N, tk.S))
        scrollbar_x.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("准备就绪 - 请选择YOLOv8模型文件")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, 
                              relief=tk.SUNKEN, font=('Arial', 9))
        status_bar.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(5, 0))
        
    def load_model(self):
        """加载YOLOv8分类模型"""
        model_path = filedialog.askopenfilename(
            title="选择YOLOv8训练模型文件 (.pt)",
            filetypes=[("PyTorch models", "*.pt"), ("All files", "*.*")],
            initialdir="runs/classify"
        )
        
        if not model_path:
            return
        
        try:
            self.status_var.set("正在加载YOLOv8模型...")
            self.root.update()
            
            # 🔥 使用ultralytics加载YOLOv8模型
            from ultralytics import YOLO
            
            print(f"正在加载模型: {model_path}")
            
            # 直接加载YOLOv8模型
            model = YOLO(model_path)
            
            # 获取类别名称
            if hasattr(model.model, 'names') and model.model.names:
                self.class_names = list(model.model.names.values())
            else:
                # 如果模型中没有类别名称，尝试从文件名推断或使用默认
                print("⚠️  模型中未找到类别名称，使用默认类别")
            
            # 保存模型
            self.model = model
            self.model_path = model_path
            
            # 界面反馈
            model_name = os.path.basename(model_path)
            self.model_label.config(text=f"已加载: {model_name} (YOLOv8)", foreground="green")
            self.status_var.set(f"YOLOv8模型加载成功: {model_name}")
            
            print(f"✅ 模型加载成功:")
            print(f"   📄 文件: {model_name}")
            print(f"   🏷️  类别: {self.class_names}")
            print(f"   📊 类别数: {len(self.class_names)}")
            
            messagebox.showinfo("成功", f"YOLOv8模型加载成功!\n文件: {model_name}\n类别数: {len(self.class_names)}")
            
        except ImportError:
            error_msg = "请先安装ultralytics库: pip install ultralytics"
            messagebox.showerror("错误", error_msg)
            print(f"❌ {error_msg}")
            self.model_label.config(text="缺少ultralytics库", foreground="red")
            self.status_var.set("请安装ultralytics库")
        except Exception as e:
            error_msg = f"YOLOv8模型加载失败: {str(e)}"
            messagebox.showerror("错误", error_msg)
            print(f"❌ 模型加载失败: {e}")
            self.model_label.config(text="模型加载失败", foreground="red")
            self.status_var.set("模型加载失败")
            self.model = None
                
    def select_image(self):
        """选择要检测的图片"""
        image_path = filedialog.askopenfilename(
            title="选择MRI图像",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("BMP files", "*.bmp"),
                ("All files", "*.*")
            ]
        )
        
        if image_path:
            self.current_image_path = image_path
            self.display_image(image_path)
            image_name = os.path.basename(image_path)
            self.status_var.set(f"已选择图片: {image_name}")
            
    def display_image(self, image_path):
        """显示选中的图片"""
        try:
            # 读取图像
            image = Image.open(image_path)
            original_size = image.size
            
            # 更新标题显示图片尺寸
            self.image_frame.config(text=f"MRI图像 ({original_size[0]}×{original_size[1]})")
            
            # 计算显示尺寸（保持比例，适应Canvas大小）
            canvas_width = 380
            canvas_height = 380
            
            # 计算缩放比例
            scale_x = canvas_width / original_size[0]
            scale_y = canvas_height / original_size[1]
            scale = min(scale_x, scale_y)
            
            new_width = int(original_size[0] * scale)
            new_height = int(original_size[1] * scale)
            
            # 调整图片大小
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # 转换为Tkinter格式
            self.photo = ImageTk.PhotoImage(image)
            
            # 清除Canvas并显示图片
            self.canvas.delete("all")
            
            # 居中显示
            x = (canvas_width - new_width) // 2
            y = (canvas_height - new_height) // 2
            self.canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
            
        except Exception as e:
            messagebox.showerror("错误", f"图片显示失败: {str(e)}")
            
    def predict_image(self):
        """使用YOLOv8对图片进行分类预测"""
        if not self.model:
            messagebox.showwarning("警告", "请先加载YOLOv8模型文件!")
            return
            
        if not self.current_image_path:
            messagebox.showwarning("警告", "请先选择要检测的图片!")
            return
            
        try:
            self.status_var.set("正在进行YOLOv8 AI检测...")
            self.root.update()
            
            print(f"🔍 开始检测图片: {os.path.basename(self.current_image_path)}")
            
            # 🔥 使用YOLOv8进行分类预测
            results = self.model(self.current_image_path, verbose=False)
            
            # 解析预测结果
            if results and len(results) > 0:
                result = results[0]  # 取第一个结果
                
                if hasattr(result, 'probs') and result.probs is not None:
                    # 获取分类概率
                    probs = result.probs.data.cpu().numpy()  # 转为numpy数组
                    
                    # 获取排序后的索引（从高到低）
                    sorted_indices = np.argsort(probs)[::-1]
                    top_indices = sorted_indices[:min(5, len(self.class_names))]  # 取前5或全部类别
                    top_conf = probs[top_indices]
                    
                    print(f"📊 预测完成:")
                    for i, (idx, conf) in enumerate(zip(top_indices, top_conf)):
                        class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
                        print(f"   {i+1}. {class_name}: {conf:.3f}")
                    
                    # 显示结果
                    self.display_classification_results(top_indices, top_conf)
                    self.status_var.set("✅ YOLOv8检测完成")
                    
                else:
                    raise Exception("模型返回结果中没有找到分类概率信息")
            else:
                raise Exception("模型没有返回有效的预测结果")
                
        except ImportError:
            error_msg = "请先安装ultralytics库: pip install ultralytics"
            messagebox.showerror("错误", error_msg)
            self.status_var.set("缺少ultralytics库")
        except Exception as e:
            error_msg = f"YOLOv8检测失败: {str(e)}"
            messagebox.showerror("错误", error_msg)
            self.status_var.set("❌ 检测失败")
            print(f"❌ 检测失败原因: {e}")
            
    def display_classification_results(self, top_indices, top_conf):
        """显示分类结果"""
        self.result_text.delete(1.0, tk.END)
        
        # 添加标题
        self.result_text.insert(tk.END, "=== YOLOv8 AI检测结果 ===\n\n")
        
        # 主要诊断结果
        top_class_idx = top_indices[0]
        top_class = self.class_names[top_class_idx] if top_class_idx < len(self.class_names) else f"Class_{top_class_idx}"
        top_prob = top_conf[0]
        
        self.result_text.insert(tk.END, f"📊 主要诊断结果\n")
        chinese_name = self.class_names_zh.get(top_class, top_class)
        self.result_text.insert(tk.END, f"类别: {chinese_name}\n")
        self.result_text.insert(tk.END, f"置信度: {top_prob:.1%}\n\n")
        
        # 详细概率分布
        self.result_text.insert(tk.END, "📈 详细概率分布\n")
        self.result_text.insert(tk.END, "-" * 30 + "\n")
        
        for i, (idx, conf) in enumerate(zip(top_indices, top_conf)):
            class_name = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
            class_name_zh = self.class_names_zh.get(class_name, class_name)
            
            # 创建进度条效果
            bar_length = 20
            filled_length = int(bar_length * conf)
            bar = "█" * filled_length + "░" * (bar_length - filled_length)
            
            self.result_text.insert(tk.END, f"{i+1}. {class_name_zh}\n")
            self.result_text.insert(tk.END, f"   {bar} {conf:.1%}\n")
            self.result_text.insert(tk.END, f"   ({class_name})\n\n")
        
        # 添加模型信息
        model_name = os.path.basename(self.model_path) if self.model_path else "Unknown"
        self.result_text.insert(tk.END, f"🤖 使用模型: {model_name}\n")
        self.result_text.insert(tk.END, f"⏰ 检测时间: {self.get_current_time()}\n")
        
        # 添加医学解释
        self.add_medical_explanation()
        
    def add_medical_explanation(self):
        """添加医学解释"""
        self.result_text.insert(tk.END, "\n" + "="*40 + "\n")
        self.result_text.insert(tk.END, "📚 医学说明\n")
        self.result_text.insert(tk.END, "="*40 + "\n")
        
        explanations = {
            "无认知障碍": "正常的大脑状态，无明显认知功能下降",
            "极轻度认知障碍": "最轻微的认知下降，可能是正常老化或早期病理变化",
            "轻度认知障碍": "轻微的认知功能下降，日常生活能力基本保持",
            "中度认知障碍": "明显的认知功能损害，影响日常生活和工作能力"
        }
        
        for condition, explanation in explanations.items():
            self.result_text.insert(tk.END, f"• {condition}:\n  {explanation}\n\n")
            
        self.result_text.insert(tk.END, "⚠️  重要提示:\n")
        self.result_text.insert(tk.END, "本YOLOv8 AI检测系统仅供辅助参考，不能替代专业医疗诊断。\n")
        self.result_text.insert(tk.END, "如有疑虑，请及时就医并咨询专业医师。\n")
        self.result_text.insert(tk.END, "\n🔬 技术说明:\n")
        self.result_text.insert(tk.END, "本系统基于YOLOv8深度学习模型，通过MRI图像特征\n")
        self.result_text.insert(tk.END, "进行阿尔茨海默病程度分类，具有较高的准确性和效率。\n")
        
    def get_current_time(self):
        """获取当前时间字符串"""
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
    def clear_results(self):
        """清空所有结果"""
        self.result_text.delete(1.0, tk.END)
        self.canvas.delete("all")
        self.canvas.create_text(200, 200, text="请选择MRI图像\n支持格式: JPG, PNG, BMP", 
                               font=('Arial', 12), fill='gray')
        self.current_image_path = None
        self.status_var.set("已清空结果 - 请选择图片重新检测")

if __name__ == "__main__":
    # 检查依赖
    try:
        from ultralytics import YOLO
        print("✅ ultralytics库已安装")
    except ImportError:
        print("❌ 请先安装ultralytics库: pip install ultralytics")
        input("按Enter键退出...")
        exit(1)
    
    # 创建主窗口
    root = tk.Tk()
    
    # 设置窗口图标和样式
    try:
        # 可以添加图标
        # root.iconbitmap('icon.ico')  # 如果有图标文件
        pass
    except:
        pass
    
    # 实例化GUI类
    app = AlzheimerDetectionGUI(root)
    
    print("🚀 阿尔茨海默病检测系统已启动")
    print("📱 支持YOLOv8分类模型")
    print("💡 请选择训练好的.pt模型文件开始使用")
    
    # 启动事件循环
    root.mainloop()