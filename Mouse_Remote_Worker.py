import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import time
import threading
import customtkinter as ctk
import queue
import sys
import os

# 1. 新增寻址函数
def get_resource_path(relative_path):
    """
    获取资源的绝对路径。
    开发环境下返回当前目录路径，打包成EXE后返回系统分配的临时解压路径。
    """
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)
# ==========================================
# 1. CONFIG
# ==========================================
class Config:
    SHOW_DEBUG_WINDOW = True          
    PRINT_LOGS = True                 
    PRINT_ALL_BLENDSHAPES = False     
    TIKTOK_MODE = False  # 💡 新增：抖音兼容模式开关 (True 为滚轮模式，False 为 PageUp/Down 模式)

    MODEL_PATH = get_resource_path('face_landmarker.task') 
    
    # ... 后面的阈值配置保持不变 ...

    # 手势判定阈值
    THRESHOLD_BLINK_EYE = 0.006       # 眼睛闭合的坐标距离阈值 (判定眨眼)
    THRESHOLD_BROW_UP = 0.40          # 眉毛高抬阈值 (Page Up)
    THRESHOLD_MOUTH_PUCKER = 0.65     # 💡 嘟嘴阈值 (Page Down)
    THRESHOLD_MOUTH_CLUTCH = 0.012    # 嘴巴判定为“闭合”的距离阈值 (激活追踪)

    # 体验设置
    CLICK_COOLDOWN = 1.0              # 点击手势冷却时间 (秒)
    NAV_COOLDOWN = 0.6                # 导航(翻页)手势冷却时间 (秒)
    SMOOTHING_FACTOR = 0.8            # 坐标平滑系数 (越低越平滑但延迟越高)
    EYE_GAZE_MULTIPLIER = 14          # 视线坐标放大倍数 (控制移动灵敏度)
    DEADZONE = 0.0035                 # 坐标死区 (像素比例)，防微抖

gui_queue = queue.Queue()

# ==========================================
# 1. 后台状态管理
# ==========================================
class RuntimeState:
    def __init__(self):
        self.smooth_x, self.smooth_y = 0, 0
        self.offset_x, self.offset_y = 0, 0
        self.is_paused = True # 默认暂停
        self.last_action_time = 0
        self.last_nav_time = 0
        self.recalibrate_needed = True

    def recalibrate(self, raw_x, raw_y):
        self.offset_x = raw_x - self.smooth_x
        self.offset_y = raw_y - self.smooth_y
        self.recalibrate_needed = False
        if Config.PRINT_LOGS: print(f"[Engine] 坐标对齐已校准。")

# ==========================================
# 2. 核心视觉引擎逻辑 (后台守护线程 - 性能优化与修Bug版)
# ==========================================
def eye_tracking_loop():
    if not os.path.exists(Config.MODEL_PATH):
        gui_queue.put("critical_error:模型文件丢失")
        if Config.PRINT_LOGS: print("❌ 核心错误：找不到模型文件")
        return

    pyautogui.FAILSAFE = False 
    screen_w, screen_h = pyautogui.size()
    
    state = RuntimeState()
    state.smooth_x, state.smooth_y = screen_w / 2, screen_h / 2 
    
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        gui_queue.put("critical_error:无法打开摄像头")
        if Config.PRINT_LOGS: print("❌ 核心错误：无法打开摄像头")
        return

    # 💡 性能优化 1：强制降低分辨率。默认1080p跑AI会把CPU撑爆，640x480足够眼控使用了
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_FPS, 30)

    base_options = python.BaseOptions(model_asset_path=Config.MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True, 
        output_facial_transformation_matrixes=False,
        num_faces=1 
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    if Config.PRINT_LOGS: print("✅ 后台视觉引擎已启动。")
    gui_queue.put("clutch_status:PAUSED")

    # 💡 BUG修复：在循环外初始化窗口，防止Windows多线程冲突导致窗口弹不出来
    if Config.SHOW_DEBUG_WINDOW:
        cv2.namedWindow('Eye Tracking Debugger', cv2.WINDOW_AUTOSIZE)

    while True:
        try:
            # 💡 性能优化 2：记录循环开始时间，用于控制帧率
            start_time = time.time()

            ret, frame = cam.read()
            if not ret: 
                time.sleep(0.05) # 没读到画面歇一会，防止空转
                continue
                
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)
            frame_h, frame_w, _ = frame.shape
            
            if len(detection_result.face_landmarks) > 0 and len(detection_result.face_blendshapes) > 0:
                landmarks = detection_result.face_landmarks[0]
                blendshapes = {shape.category_name: shape.score for shape in detection_result.face_blendshapes[0]}
                
                # --- 日志记录逻辑 ---
                if Config.PRINT_ALL_BLENDSHAPES:
                    pucker = blendshapes.get('mouthPucker', 0)
                    funnel = blendshapes.get('mouthFunnel', 0)
                    jaw_open = blendshapes.get('jawOpen', 0)
                    jaw_fwd = blendshapes.get('jawForward', 0)
                    puff = blendshapes.get('cheekPuff', 0)
                    squint_l = blendshapes.get('eyeSquintLeft', 0)
                    squint_r = blendshapes.get('eyeSquintRight', 0)
                    brow_down = blendshapes.get('browDownRight', 0)
                    time_str = time.strftime("%H:%M:%S")
                    log_line = f"{time_str},{pucker:.4f},{funnel:.4f},{jaw_open:.4f},{jaw_fwd:.4f},{puff:.4f},{squint_l:.4f},{squint_r:.4f},{brow_down:.4f}\n"
                    try:
                        if not os.path.exists("expression_logs.csv") or os.path.getsize("expression_logs.csv") == 0:
                            with open("expression_logs.csv", "w", encoding="utf-8") as f:
                                f.write("Time,MouthPucker,MouthFunnel,JawOpen,JawForward,CheekPuff,SquintLeft,SquintRight,BrowDown\n")
                        with open("expression_logs.csv", "a", encoding="utf-8") as f:
                            f.write(log_line)
                    except Exception: pass

                # --- A. 物理坐标特征点提取 ---
                mouth_dist = abs(landmarks[13].y - landmarks[14].y)
                left_eye_dist = abs(landmarks[145].y - landmarks[159].y)
                right_eye_dist = abs(landmarks[374].y - landmarks[386].y)
                gaze_pt = landmarks[474] 

                if Config.SHOW_DEBUG_WINDOW:
                    cv2.circle(frame, (int(landmarks[13].x*frame_w), int(landmarks[13].y*frame_h)), 2, (0,0,255), -1)
                    cv2.circle(frame, (int(landmarks[14].x*frame_w), int(landmarks[14].y*frame_h)), 2, (0,0,255), -1)
                    cv2.circle(frame, (int(landmarks[159].x*frame_w), int(landmarks[159].y*frame_h)), 2, (0,255,255), -1)
                    cv2.circle(frame, (int(landmarks[145].x*frame_w), int(landmarks[145].y*frame_h)), 2, (0,255,255), -1)
                    cv2.circle(frame, (int(landmarks[386].x*frame_w), int(landmarks[386].y*frame_h)), 2, (255,0,0), -1)
                    cv2.circle(frame, (int(landmarks[374].x*frame_w), int(landmarks[374].y*frame_h)), 2, (255,0,0), -1)
                    cv2.circle(frame, (int(gaze_pt.x*frame_w), int(gaze_pt.y*frame_h)), 4, (0,255,0), -1)
                    
                    left_brow_indices = [70, 63, 105, 66, 107]
                    for idx in left_brow_indices:
                        cv2.circle(frame, (int(landmarks[idx].x*frame_w), int(landmarks[idx].y*frame_h)), 2, (128, 0, 128), -1)
                    
                    right_brow_indices = [336, 296, 334, 293, 300]
                    for idx in right_brow_indices:
                        cv2.circle(frame, (int(landmarks[idx].x*frame_w), int(landmarks[idx].y*frame_h)), 2, (0, 165, 255), -1)

                    cv2.putText(frame, f"Mouth: {mouth_dist:.4f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"L: {left_eye_dist:.4f} R: {right_eye_dist:.4f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # --- B. 离合器逻辑 ---
                if mouth_dist < Config.THRESHOLD_MOUTH_CLUTCH:
                    if state.is_paused:
                        state.is_paused, state.recalibrate_needed = False, True 
                        if Config.PRINT_LOGS: print("[CLUTCH] 追踪激活")
                        gui_queue.put("clutch_status:RUNNING")
                else:
                    if not state.is_paused:
                        state.is_paused = True
                        if Config.PRINT_LOGS: print("[CLUTCH] 追踪暂停")
                        gui_queue.put("clutch_status:PAUSED")

                # --- C. 鼠标移动逻辑 ---
                if not state.is_paused:
                    raw_screen_x = screen_w / frame_w * (gaze_pt.x * frame_w * Config.EYE_GAZE_MULTIPLIER)
                    raw_screen_y = screen_h / frame_h * (gaze_pt.y * frame_h * Config.EYE_GAZE_MULTIPLIER)
                    
                    if state.recalibrate_needed: state.recalibrate(raw_screen_x, raw_screen_y)
                    
                    target_x = min(max(raw_screen_x - state.offset_x, 0), screen_w - 1)
                    target_y = min(max(raw_screen_y - state.offset_y, 0), screen_h - 1)
                    
                    diff_x = abs(target_x - state.smooth_x) / screen_w
                    diff_y = abs(target_y - state.smooth_y) / screen_h
                    
                    if diff_x > Config.DEADZONE or diff_y > Config.DEADZONE:
                        state.smooth_x = state.smooth_x * Config.SMOOTHING_FACTOR + target_x * (1 - Config.SMOOTHING_FACTOR)
                        state.smooth_y = state.smooth_y * Config.SMOOTHING_FACTOR + target_y * (1 - Config.SMOOTHING_FACTOR)
                        try: pyautogui.moveTo(state.smooth_x, state.smooth_y) 
                        except: pass

                # --- D. 手势检测 ---
                if not state.is_paused:
                    current_time = time.time()
                    in_click_cooldown = (current_time - state.last_action_time < Config.CLICK_COOLDOWN)
                    in_nav_cooldown = (current_time - state.last_nav_time < Config.NAV_COOLDOWN)

                    if not in_click_cooldown:
                        left_closed = left_eye_dist < Config.THRESHOLD_BLINK_EYE
                        right_closed = right_eye_dist < Config.THRESHOLD_BLINK_EYE

                        if left_closed and right_closed:
                            try: pyautogui.doubleClick()
                            except: pass
                            state.last_action_time = current_time
                            gui_queue.put("action_triggered:click_double") 
                        elif left_closed and not right_closed:
                            try: pyautogui.click(button='left')
                            except: pass
                            state.last_action_time = current_time
                            gui_queue.put("action_triggered:click_left") 
                        elif right_closed and not left_closed:
                            try: pyautogui.click(button='right')
                            except: pass
                            state.last_action_time = current_time
                            gui_queue.put("action_triggered:click_right") 

                    # D2. 面部表情 (导航/翻页)
                    if not in_nav_cooldown:
                        # 眉毛高抬 -> 向上翻
                        if blendshapes['browInnerUp'] > Config.THRESHOLD_BROW_UP:
                            if Config.TIKTOK_MODE:
                                pyautogui.scroll(400)  # 滚轮向上
                                if Config.PRINT_LOGS: print("🖱️ [Scroll] 滚轮向上 (抖音模式)")
                            else:
                                pyautogui.press('pgup')
                                if Config.PRINT_LOGS: print("⬆️ [Action] Page Up")
                            
                            state.last_nav_time = current_time
                            gui_queue.put("action_triggered:up") 
                        
                        # 嘟起嘴巴 -> 向下翻
                        elif blendshapes.get('mouthPucker', 0) > Config.THRESHOLD_MOUTH_PUCKER:
                            if Config.TIKTOK_MODE:
                                pyautogui.scroll(-400) # 滚轮向下
                                if Config.PRINT_LOGS: print("🖱️ [Scroll] 滚轮向下 (抖音模式)")
                            else:
                                pyautogui.press('pgdn')
                                if Config.PRINT_LOGS: print("⬇️ [Action] Page Down")
                                
                            state.last_nav_time = current_time
                            gui_queue.put("action_triggered:down") 

            # 💡 BUG修复：渲染逻辑外置，确保无论是否识别到人脸，waitKey都在运作以防窗口卡死
            if Config.SHOW_DEBUG_WINDOW:
                cv2.putText(frame, "Debug Mode - Press ESC to close", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.imshow('Eye Tracking Debugger', frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    if Config.PRINT_LOGS: print("[Engine] 调试预览窗口已关闭。")
                    cv2.destroyWindow('Eye Tracking Debugger')
                    Config.SHOW_DEBUG_WINDOW = False 

            # 💡 性能优化 3：如果电脑这帧处理太快，稍微休眠一下让出 CPU 资源 (限制最高30帧)
            elapsed = time.time() - start_time
            if elapsed < 0.033:  
                time.sleep(0.033 - elapsed)

        except Exception as main_e:
            time.sleep(0.01) 

    cam.release()
    cv2.destroyAllWindows()

# ==========================================
# 3. 前端界面渲染 (多窗口解耦 + 6按键版)
# ==========================================
class UsageHintWindow(ctk.CTkToplevel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.title("使用说明")
        self.geometry("260x220+230+100") 
        self.attributes("-topmost", True)
        self.configure(fg_color="#1e1e1e")
        
        info_font = ctk.CTkFont(family="Microsoft YaHei", size=13)
        
        self.usage_box = ctk.CTkTextbox(self, width=240, height=200, corner_radius=10,
                                        fg_color="#2a2a2a", text_color="#d0d0d0",
                                        font=info_font, wrap="word")
        self.usage_box.pack(pady=10, padx=10, fill="both", expand=True)
        
        instruction_text = (
            "【手势指南】\n"
            "------------------\n"
            "👄 张嘴 : 暂停追踪 (冻结)\n"
            "👄 闭嘴 : 激活追踪 (随动)\n"
            "👁️ 眨左眼 : 单击左键\n"
            "👁️ 眨右眼 : 单击右键\n"
            "👁️👁️ 双眼眨 : 双击\n"
            "🤨 眉毛高抬 : Page Up\n"
            "😙 嘟起嘴巴 : Page Down\n" # 💡 提示文案
            "------------------\n"
            "※ 主控台按钮可直接点击测试"
        )
        self.usage_box.insert("1.0", instruction_text)
        self.usage_box.configure(state="disabled")

class EyeMouseConsoleGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("灵动视眸")
        window_w, window_h = 160, 680 
        pos_x, pos_y = 50, self.winfo_screenheight() - window_h - 100
        self.geometry(f"{window_w}x{window_h}+{pos_x}+{pos_y}") 
        self.attributes("-topmost", True) 
        self.overrideredirect(True) 
        self.configure(fg_color="#1e1e1e")

        self.btn_font = ctk.CTkFont(family="Microsoft YaHei", size=18, weight="bold")
        self.info_font = ctk.CTkFont(family="Microsoft YaHei", size=14)
        
        self.hint_window = None 

        self.title_frame = ctk.CTkFrame(self, fg_color="#2c2c2c", height=30, corner_radius=0)
        self.title_frame.pack(fill="x", pady=0)
        ctk.CTkLabel(self.title_frame, text=" 灵动视眸 ", font=self.info_font, text_color="#bbbbbb").pack(side="left", padx=10)
        ctk.CTkButton(self.title_frame, text="×", font=("Consolas", 18, "bold"),
                      width=30, height=24, corner_radius=0, fg_color="transparent", 
                      hover_color="#d13100", text_color="#ffffff",
                      command=self.exit_app).pack(side="right", fill="y")
        
        self.title_frame.bind("<ButtonPress-1>", self.on_window_drag_start)
        self.title_frame.bind("<B1-Motion>", self.on_window_drag_motion)
        
        # B. 状态提示 & 说明按钮
        self.status_lbl = ctk.CTkLabel(self, text="初始化中...", font=self.info_font, text_color="#00ffcc")
        self.status_lbl.pack(pady=(10, 5))
        
        ctk.CTkButton(self, text="📖 打开说明", font=ctk.CTkFont(size=12), width=100, height=24,
                      fg_color="#3a3a3a", hover_color="#5a5a5a", 
                      command=self.open_hint_window).pack(pady=(0, 5))

        # 💡 新增：抖音模式切换开关
        self.mode_switch = ctk.CTkSwitch(self, text="抖音模式", font=ctk.CTkFont(size=12),
                                         command=self.toggle_tiktok_mode,
                                         progress_color="#fe2c55") # 抖音红
        self.mode_switch.pack(pady=(0, 10))
        # 根据 Config 初始状态设置开关
        if Config.TIKTOK_MODE:
            self.mode_switch.select()

        btn_config = [
            ("🖱️ L-Click", "#186fb9", "#135a96", self.manual_click_left, "click_left"),
            ("🖱️ R-Click", "#4a90e2", "#357abd", self.manual_click_right, "click_right"),
            ("🖱️ Double", "#5c2b91", "#421e6b", self.manual_click_double, "click_double"),
            ("⬆️ Up", "#188b40", "#136b30", self.manual_up, "up"),
            ("⬇️ Down", "#9f731c", "#7c5915", self.manual_down, "down"),
            ("🔄 Reset", "#a64448", "#823438", self.manual_reset_cursor, "reset")
        ]
        
        self.buttons = {}
        for text, fg, hover, cmd, key in btn_config:
            btn = ctk.CTkButton(self, text=text, font=self.btn_font, corner_radius=15, height=60,
                                fg_color=fg, hover_color=hover, command=cmd)
            btn.pack(pady=6, padx=10, fill="x")
            self.buttons[key] = btn

        self.check_action_queue()

    def open_hint_window(self):
        if self.hint_window is None or not self.hint_window.winfo_exists():
            self.hint_window = UsageHintWindow(self)
        else:
            self.hint_window.focus() 

    # 💡 新增：切换函数
    def toggle_tiktok_mode(self):
        Config.TIKTOK_MODE = self.mode_switch.get()
        mode_name = "滚轮模式" if Config.TIKTOK_MODE else "键盘模式"
        if Config.PRINT_LOGS: print(f"已切换至: {mode_name}")

    def manual_click_left(self):
        pyautogui.click(button='left') 
        self.flash_button(self.buttons["click_left"])

    def manual_click_right(self):
        pyautogui.click(button='right') 
        self.flash_button(self.buttons["click_right"])

    def manual_click_double(self):
        pyautogui.doubleClick() 
        self.flash_button(self.buttons["click_double"])

    def manual_up(self):
        pyautogui.press('pgup')
        self.flash_button(self.buttons["up"])

    def manual_down(self):
        pyautogui.press('pgdn')
        self.flash_button(self.buttons["down"])

    def manual_reset_cursor(self):
        sw, sh = pyautogui.size()
        pyautogui.moveTo(sw/2, sh/2)
        self.flash_button(self.buttons["reset"])

    def on_window_drag_start(self, event):
        self._drag_start_x = event.x
        self._drag_start_y = event.y
        
    def on_window_drag_motion(self, event):
        x = self.winfo_x() - self._drag_start_x + event.x
        y = self.winfo_y() - self._drag_start_y + event.y
        self.geometry(f"+{x}+{y}")

    def check_action_queue(self):
        try:
            while True:
                message = gui_queue.get_nowait()
                if message.startswith("clutch_status:"):
                    status = message.split(":")[1]
                    if status == "RUNNING":
                        self.status_lbl.configure(text="运行中...", text_color="#00ffcc")
                    elif status == "PAUSED":
                        self.status_lbl.configure(text="暂停 (Clutch)", text_color="#d13100")
                elif message.startswith("action_triggered:"):
                    action_type = message.split(":")[1]
                    if action_type in self.buttons:
                        self.flash_button(self.buttons[action_type])
        except queue.Empty: pass
        self.after(100, self.check_action_queue)

    def flash_button(self, button_widget):
        original_color = button_widget.cget("fg_color")
        original_hover = button_widget.cget("hover_color")
        button_widget.configure(fg_color="#00d16c", hover_color="#00d16c")
        self.after(400, lambda: button_widget.configure(fg_color=original_color, hover_color=original_hover))
        
    def exit_app(self):
        if Config.PRINT_LOGS: print("项目安全退出。")
        self.destroy()

# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == "__main__":
    vision_thread = threading.Thread(target=eye_tracking_loop, daemon=True)
    vision_thread.start()
    app = EyeMouseConsoleGUI()
    app.mainloop()