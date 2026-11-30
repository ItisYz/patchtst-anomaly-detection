import gradio as gr
import torch
import numpy as np
import matplotlib.pyplot as plt
from src.patchtst import PatchTSTAE

# ==================== 模型加载 ====================
WINDOW = 24
DEVICE = "cpu"
ckpt = torch.load("weights/patchtst_ae.pt", map_location=DEVICE, weights_only=False)
model = PatchTSTAE(window_len=24, patch_size=4, stride=4, d_model=64, nhead=2, n_layers=2).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

TRAIN_MEAN = ckpt["mean"]
TRAIN_STD = ckpt["std"]
THRESHOLD = ckpt["threshold"]

# ==================== 检测函数 ====================
def detect(series_str):
    arr = np.array([float(x.strip()) for x in series_str.split(",")])
    if len(arr) < WINDOW:
        return f"❌ 输入长度不足，至少需要 {WINDOW} 个数值", None
    arr = arr[:WINDOW]
    arr_norm = (arr - TRAIN_MEAN) / TRAIN_STD

    x = torch.from_numpy(arr_norm).float().unsqueeze(0).unsqueeze(-1).to(DEVICE)
    with torch.no_grad():
        recon = model(x)
        loss = torch.mean((recon - x) ** 2).item()
        recon_arr = recon.squeeze().cpu().numpy()

    # 反归一化
    recon_origin = recon_arr * TRAIN_STD + TRAIN_MEAN

    # 判定结果
    is_anomaly = loss > THRESHOLD
    status = "🔴 异常" if is_anomaly else "🟢 正常"
    result_text = f"""
### 检测结果：{status}

- **重构误差**：{loss:.6f}
- **判定阈值**：{THRESHOLD:.6f}
- **输入长度**：{WINDOW} 个时间步
    """

    # 绘制对比图
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(arr, label="Original", color="#1f77b4", linewidth=2)
    ax.plot(recon_origin, label="Reconstruction", color="#ff7f0e", linestyle="--", linewidth=2)
    ax.fill_between(range(WINDOW), arr, recon_origin, alpha=0.2, color="red")
    ax.set_title("Original vs Reconstruction")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()

    return result_text, fig

# ==================== 页面布局 ====================
with gr.Blocks(title="PatchTST 时序异常检测") as demo:
    gr.Markdown("""
    # 📈 PatchTST 时序异常检测系统
    基于 PatchTST 自编码器的无监督异常检测，通过重构误差识别时序数据中的异常波动。
    """)

    with gr.Row():
        # 左侧：输入区
        with gr.Column(scale=1):
            gr.Markdown("### 输入数据")
            input_text = gr.Textbox(
                label="时序数据（逗号分隔，至少24个数值）",
                value="40,42,39,41,43,40,38,44,42,41,39,40,43,45,41,37,39,42,40,41,44,43,38,40",
                lines=5
            )
            btn = gr.Button("🔍 开始检测", variant="primary")

            gr.Markdown(f"""
            ### 模型参数
            - 窗口长度：{WINDOW}
            - 判定阈值：`{THRESHOLD:.4f}`
            - 归一化：训练集全局均值/标准差
            """)

        # 右侧：结果区
        with gr.Column(scale=2):
            gr.Markdown("### 检测结果")
            output_text = gr.Markdown()
            output_plot = gr.Plot(label="重构对比图")

    gr.Markdown("""
    💡 **使用说明**
    1. 输入一段逗号分隔的数值序列（至少24个）
    2. 点击「开始检测」，查看重构误差与判定结果
    3. 重构误差超过阈值即判定为异常
    """)

    btn.click(
        fn=detect,
        inputs=input_text,
        outputs=[output_text, output_plot]
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
