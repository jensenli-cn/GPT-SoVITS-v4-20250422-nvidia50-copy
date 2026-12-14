import subprocess
import os
import itertools
import time

# ---------- 固定路径 ----------
base_dir = os.getcwd()
python_exe = os.path.join(base_dir, "Python310", "python.exe")
cli_script = os.path.join(base_dir, "GPT_SoVITS", "inference_cli.py")

# 固定参数
gpt_model = os.path.join(base_dir, "GPT_weights_v2Pro", "hh1-e15.ckpt")
sovits_model = os.path.join(base_dir, "SoVITS_weights_v4", "hh1_e4_s760_l32.pth")
ref_audio = os.path.join(base_dir, "output", "slicer_opt", "8分30录音(1).mp3_0000046080_0000275200.wav")
ref_text = "场景一刚开播还没有进新人，前五分钟疯狂喊三角洲行动，三角洲碰碰车。"
ref_language = "中文"
target_text = "《三角洲行动》是一款由琳琅天上团队研发运营的新一代战术射击品质标杆游戏。交战搜索搞定就撤、24vs24海陆空载具协同作战、重火力场景破坏瞬间扭转战局、海量随机事件突发、电影级剧情战役复刻……三大玩法模式，将为你提供丰富又刺激的作战体验。快来加入这场惊险刺激的战斗吧！"
target_language = "中文"
output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)

text_mode = "text"

# ---------- 参数网格 ----------
top_k_values = list(range(1, 10, 2))                     # [1,3,5,7,9]
top_p_values = [round(0.75 + i * 0.04, 2) for i in range(6)]  # 6个
temperature_values = [round(i / 10.0, 1) for i in range(3, 8)] # [0.3,0.4,0.5,0.6,0.7]

total_tasks = len(top_k_values) * len(top_p_values) * len(temperature_values)
print(f"总组合数: {total_tasks}")

# 超时时间（秒），根据实际情况调整，这里设为 600 秒（10分钟）
TIMEOUT_SECONDS = 600

# ---------- 单个任务函数（含超时） ----------
def run_inference(k, p, t):
    output_file = f"hh1_output_k{k}_p{p:.2f}_t{t:.1f}.wav"
    output_path = os.path.join(output_dir, output_file)

    # 如果文件已存在，跳过
    if os.path.exists(output_path):
        print(f"[跳过] {output_file} 已存在")
        return True  # 视为成功

    cmd = [
        python_exe, cli_script,
        "--gpt_model", gpt_model,
        "--sovits_model", sovits_model,
        "--ref_audio", ref_audio,
        "--ref_text", ref_text,
        "--ref_language", ref_language,
        "--target_text", target_text,
        "--target_language", target_language,
        "--output_path", output_dir,
        "--output_file", output_file,
        "--top_k", str(k),
        "--top_p", f"{p:.2f}",
        "--temperature", f"{t:.1f}",
        "--text_mode", text_mode
    ]

    print(f"[启动] k={k}, p={p:.2f}, t={t:.1f} -> {output_file}")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        start_time = time.time()
        # 循环读取输出，同时检查超时
        while True:
            # 非阻塞读取一行
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break  # 进程结束且无更多输出
            if line:
                print(f"[{k},{p:.2f},{t:.1f}] {line.strip()}")
            # 检查是否超时
            if time.time() - start_time > TIMEOUT_SECONDS:
                proc.kill()
                print(f"[超时] k={k}, p={p:.2f}, t={t:.1f} 超过 {TIMEOUT_SECONDS} 秒，强制终止")
                return False
        proc.wait()
        if proc.returncode == 0:
            print(f"[成功] {output_file}")
            return True
        else:
            print(f"[失败] {output_file} 返回码 {proc.returncode}")
            return False
    except Exception as e:
        print(f"[异常] k={k}, p={p:.2f}, t={t:.1f} 出错: {e}")
        try:
            proc.kill()
        except:
            pass
        return False

# ---------- 单线程顺序执行 ----------
if __name__ == "__main__":
    # 生成所有参数组合（按顺序）
    param_combinations = list(itertools.product(top_k_values, top_p_values, temperature_values))
    
    success_count = 0
    fail_count = 0
    for idx, (k, p, t) in enumerate(param_combinations, 1):
        print(f"\n===== 进度: {idx}/{total_tasks} =====")
        ok = run_inference(k, p, t)
        if ok:
            success_count += 1
        else:
            fail_count += 1
        print(f"当前成功: {success_count}, 失败: {fail_count}")
    
    print(f"\n所有任务完成。成功: {success_count}, 失败: {fail_count}")