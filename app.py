import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors
import tempfile
import os
import requests
import pandas as pd
import io
from datetime import datetime, timedelta

# ====================== 1. 页面基础配置 ======================
st.set_page_config(
    page_title="草莓成熟度智能检测系统",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🍓 草莓成熟度智能检测系统")

# ===== 使用引导说明 =====
with st.expander("📖 使用说明与拍摄建议", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📸 拍摄建议**")
        st.caption("• 光线充足，避免逆光和阴影\n• 草莓清晰无遮挡，正对果实拍摄\n• 尽量保持镜头与果实平行")
    with col2:
        st.markdown("⚙️ 参数说明")
        st.caption("• 置信度越高，检测越严格\n• 建议默认0.25，漏检就调低\n• 误检多就适当调高阈值")
    with col3:
        st.markdown("**💡 功能说明**")
        st.caption("• 支持单张/批量/视频/摄像头检测\n• 自动生成种植建议，可导出报告\n• 结果图自动保存到本地D盘文件夹")

# ===== 标签页：检测中心 + 数据统计 =====
tab_detect, tab_stats = st.tabs(["🔍 检测中心", "📊 数据统计"])

# ====================== 2. 初始化全局状态 ======================
if "latest_count" not in st.session_state:
    st.session_state.latest_count = {}
    st.session_state.latest_total = 0
    st.session_state.latest_advice = ""
    st.session_state.latest_detections = []
    st.session_state.has_result = False

if "last_img_name" not in st.session_state:
    st.session_state.last_img_name = ""

if "history_list" not in st.session_state:
    st.session_state.history_list = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = []
    st.session_state.batch_finished = False

if "last_ai_gen_time" not in st.session_state:
    st.session_state.last_ai_gen_time = datetime.now() - timedelta(hours=24)

SAVE_DIR = r"D:\草莓检测结果"
os.makedirs(SAVE_DIR, exist_ok=True)

# 推理缩放宽度，兼顾速度和精度
INFER_WIDTH = 640

# ====================== 3. 加载YOLO模型 ======================
@st.cache_resource
def load_model():
    model = YOLO("best.pt")
    return model

model = load_model()
class_names = model.names

# ====================== 4. 侧边栏控制面板 ======================
with st.sidebar:
    st.header("⚙️ 检测参数设置")

    st.subheader("输入源类型")
    source_type = st.radio(
        "选择检测方式",
        ["单张图片检测", "批量图片检测", "视频检测", "摄像头实时检测"],
        index=0
    )

    st.divider()

    st.subheader("检测阈值")
    conf_threshold = st.slider(
        "置信度阈值",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.01
    )

    iou_threshold = st.slider(
        "IOU 阈值",
        min_value=0.0,
        max_value=1.0,
        value=0.45,
        step=0.01
    )

    if source_type in ["视频检测", "摄像头实时检测"]:
        st.subheader("流畅度与自动更新")
        frame_skip = st.slider(
            "检测跳帧数",
            min_value=1,
            max_value=6,
            value=2,
            step=1
        )
        auto_ai_enable = st.checkbox("检测到草莓后自动生成建议", value=True)
        ai_interval = st.slider(
            "自动更新间隔（秒）",
            min_value=30,
            max_value=180,
            value=60,
            step=10
        )

    st.divider()

    st.subheader("保存设置")
    save_result = st.checkbox("自动保存结果图到D盘", value=True)

    st.divider()

    st.subheader("🤖 AI 种植建议")
    generate_ai_btn = st.button("手动生成建议", type="primary", use_container_width=True)
    st.caption("建议结果显示在右侧信息区顶部")

    st.divider()
    st.subheader("📤 导出报告")
    export_excel = st.button("导出 Excel 检测报告", use_container_width=True)
    export_txt = st.button("导出文本检测报告", use_container_width=True)

# ====================== 5. AI调用函数（密钥从环境变量读取） ======================
def get_ai_advice_sync(count_dict, total, retry=1):
    """带自动重试的AI调用，密钥从环境变量读取"""
    if not count_dict:
        return "暂无检测结果，无法生成建议。"
    
    # 从环境变量读取密钥，云端部署时从Secrets获取
    ARK_API_KEY = os.getenv("ARK_API_KEY", "")
    if not ARK_API_KEY:
        return "未配置API密钥，请在后台Secrets中添加ARK_API_KEY。"
    
    count_text = "、".join([f"{k}{v}个" for k, v in count_dict.items()])
    
    prompt = f"""
你是资深草莓种植技术员。
当前检测结果：{count_text}，总计{total}个草莓

请结合以上结果，分4点给出详细实用的建议：
1. 采摘时机：说明不同成熟度果实的采摘标准、最佳采摘时间段、采摘注意事项
2. 保鲜储存：说明适宜的储存温度、湿度、预计保鲜时长、储存小技巧
3. 水肥管理：结合当前成熟度给出浇水频率、施肥种类和用量建议
4. 病害防控：针对当前成熟度，说明高发病害种类和预防措施

要求语言通俗直白，适合果农阅读，总字数控制在200字左右，分点清晰。
    """.strip()

    api_url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {ARK_API_KEY}"
    }
    payload = {
        "model": "doubao-seed-2-1-lite-260915",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "max_tokens": 400
    }

    for attempt in range(retry + 1):
        try:
            resp = requests.post(api_url, headers=headers, json=payload, timeout=(5, 45))
            resp_data = resp.json()
            return resp_data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt < retry:
                continue
            return f"生成失败，请手动重试。错误：{str(e)[:30]}"

# ====================== 6. 通用检测函数（缩放加速） ======================
def detect_image_fast(img_bgr, file_name="未命名"):
    h, w = img_bgr.shape[:2]
    scale = INFER_WIDTH / w
    infer_h = int(h * scale)
    infer_img = cv2.resize(img_bgr, (INFER_WIDTH, infer_h))

    results = model.predict(infer_img, conf=conf_threshold, iou=iou_threshold)
    
    annotated_img = img_bgr.copy()
    annotator = Annotator(annotated_img, line_width=2, font_size=0.5)

    detections = []
    count_dict = {}
    for result in results:
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy() / scale
            conf = box.conf.item()
            cls_id = int(box.cls.item())
            cls_name = class_names[cls_id]
            label = f"{cls_name} {conf:.2f}"
            
            detections.append({
                "类别": cls_name,
                "置信度": round(conf, 2),
                "左上角(x,y)": f"{int(xyxy[0])}, {int(xyxy[1])}",
                "右下角(x,y)": f"{int(xyxy[2])}, {int(xyxy[3])}"
            })
            count_dict[cls_name] = count_dict.get(cls_name, 0) + 1
            annotator.box_label(xyxy, label, color=colors(cls_id, True))
    
    if save_result:
        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(file_name)[0]
        save_path = os.path.join(SAVE_DIR, f"{base_name}_检测结果_{time_str}.jpg")
        cv2.imwrite(save_path, annotator.result())
    
    return {
        "file_name": file_name,
        "total": len(detections),
        "count_dict": count_dict,
        "detections": detections,
        "annotated_bgr": annotator.result()
    }

# ====================== 7. 报告生成函数 ======================
def generate_report_data(count_dict, total, is_batch=False, batch_list=None):
    now_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if not is_batch:
        count_text = "\n".join([f"{k}：{v}个" for k, v in count_dict.items()])
        report = {
            "检测时间": now_time,
            "草莓总数": total,
            "分类统计": count_text,
            "AI种植建议": st.session_state.latest_advice
        }
        return report
    else:
        rows = []
        total_all = 0
        count_all = {}
        for item in batch_list:
            rows.append({
                "文件名": item["file_name"],
                "草莓总数": item["total"],
                "分类统计": "、".join([f"{k}{v}个" for k, v in item["count_dict"].items()])
            })
            total_all += item["total"]
            for k, v in item["count_dict"].items():
                count_all[k] = count_all.get(k, 0) + v
        
        summary = {
            "检测时间": now_time,
            "图片总数": len(batch_list),
            "草莓总数量": total_all,
            "全部分类统计": "、".join([f"{k}{v}个" for k, v in count_all.items()]),
            "AI种植建议": st.session_state.latest_advice
        }
        return summary, rows

def export_excel_report(is_batch=False):
    if not st.session_state.has_result:
        return None
    
    if not is_batch:
        report = generate_report_data(
            st.session_state.latest_count,
            st.session_state.latest_total
        )
        df = pd.DataFrame(list(report.items()), columns=["项目", "内容"])
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="检测报告")
        output.seek(0)
        return output
    else:
        summary, rows = generate_report_data(None, 0, True, st.session_state.batch_results)
        df_summary = pd.DataFrame(list(summary.items()), columns=["项目", "内容"])
        df_detail = pd.DataFrame(rows)
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df_summary.to_excel(writer, index=False, sheet_name="汇总报告")
            df_detail.to_excel(writer, index=False, sheet_name="明细数据")
        output.seek(0)
        return output

def export_txt_report(is_batch=False):
    if not st.session_state.has_result:
        return None
    
    if not is_batch:
        report = generate_report_data(
            st.session_state.latest_count,
            st.session_state.latest_total
        )
        text = "===== 草莓成熟度检测报告 =====\n"
        for k, v in report.items():
            text += f"\n【{k}】\n{v}\n"
        text += "\n=============================="
        return text
    else:
        summary, rows = generate_report_data(None, 0, True, st.session_state.batch_results)
        text = "===== 草莓批量检测汇总报告 =====\n"
        for k, v in summary.items():
            text += f"\n【{k}】\n{v}\n"
        text += "\n\n【明细数据】\n"
        for i, row in enumerate(rows):
            text += f"\n第{i+1}张 - {row['文件名']}：{row['草莓总数']}个草莓，{row['分类统计']}"
        text += "\n\n=============================="
        return text

# ====================== 8. 检测中心页面 ======================
with tab_detect:
    col_img, col_info = st.columns([2, 1])

    # ---------- 模式1：单张图片检测 ----------
    if source_type == "单张图片检测":
        with col_img:
            st.subheader("单张图片检测")
            uploaded_img = st.file_uploader(
                "上传一张草莓图片",
                type=["jpg", "jpeg", "png", "bmp"]
            )

        with col_info:
            st.subheader("💡 AI种植建议")
            ai_right_box = st.empty()
            if st.session_state.latest_advice and st.session_state.has_result:
                ai_right_box.info(st.session_state.latest_advice)
            else:
                ai_right_box.caption("检测完成后自动生成建议")

            st.subheader("📊 检测详情")
            detail_box = st.empty()

        if uploaded_img is not None:
            current_img_name = uploaded_img.name
            try:
                image = Image.open(uploaded_img)
                img_array = np.array(image)
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
                # 大图自动压缩
                h, w = img_bgr.shape[:2]
                if w > 1600:
                    scale = 1600 / w
                    new_h = int(h * scale)
                    img_bgr = cv2.resize(img_bgr, (1600, new_h))
                    
            except Exception as e:
                st.error("图片读取失败，请检查文件是否损坏")
                st.stop()

            result = detect_image_fast(img_bgr, current_img_name)

            st.session_state.latest_count = result["count_dict"]
            st.session_state.latest_total = result["total"]
            st.session_state.latest_detections = result["detections"]
            st.session_state.has_result = True
            st.session_state.batch_finished = False

            # 换图自动重新生成AI
            if current_img_name != st.session_state.last_img_name:
                st.session_state.last_img_name = current_img_name
                advice = get_ai_advice_sync(result["count_dict"], result["total"])
                st.session_state.latest_advice = advice
                st.session_state.last_ai_gen_time = datetime.now()

            # 加入历史记录
            history_item = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total": result["total"],
                "count": result["count_dict"],
                "img_rgb": cv2.cvtColor(result["annotated_bgr"], cv2.COLOR_BGR2RGB)
            }
            st.session_state.history_list.insert(0, history_item)
            if len(st.session_state.history_list) > 20:
                st.session_state.history_list.pop()

            result_rgb = cv2.cvtColor(result["annotated_bgr"], cv2.COLOR_BGR2RGB)

            with col_img:
                st.image(result_rgb, caption="检测结果图", use_column_width=True)
                st.download_button(
                    label="💾 下载当前结果图",
                    data=cv2.imencode('.jpg', result["annotated_bgr"])[1].tobytes(),
                    file_name="草莓检测结果.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

            with detail_box.container():
                st.metric("检测到的草莓总数", result["total"])
                st.write("**分类统计：**")
                for cls, cnt in result["count_dict"].items():
                    st.write(f"- {cls}：{cnt} 个")
                
                with st.expander("查看详细位置坐标", expanded=False):
                    st.dataframe(result["detections"], use_container_width=True)

            ai_right_box.info(st.session_state.latest_advice)

        else:
            st.session_state.last_img_name = ""
            st.session_state.latest_advice = ""
            st.session_state.has_result = False

    # ---------- 模式2：批量图片检测 ----------
    elif source_type == "批量图片检测":
        if st.session_state.last_img_name:
            st.session_state.latest_advice = ""
            st.session_state.has_result = False
            st.session_state.last_img_name = ""

        with col_img:
            st.subheader("批量图片检测")
            uploaded_files = st.file_uploader(
                "按住Ctrl可多选",
                type=["jpg", "jpeg", "png", "bmp"],
                accept_multiple_files=True
            )

            start_batch_btn = st.button("🚀 开始批量检测", type="primary", use_container_width=True)

        with col_info:
            st.subheader("💡 AI种植建议")
            ai_right_batch = st.empty()
            if st.session_state.latest_advice and st.session_state.batch_finished:
                ai_right_batch.info(st.session_state.latest_advice)
            else:
                ai_right_batch.caption("全部检测完成后自动生成汇总建议")

            st.subheader("📊 批量检测汇总")
            batch_detail_box = st.empty()

        if start_batch_btn and uploaded_files:
            batch_results = []
            progress_bar = st.progress(0)
            status_text = st.empty()

            total_files = len(uploaded_files)
            total_count_all = 0
            count_all = {}

            for idx, file in enumerate(uploaded_files):
                status_text.text(f"正在检测第 {idx+1}/{total_files} 张：{file.name}")
                progress_bar.progress(int((idx+1)/total_files * 100))

                try:
                    image = Image.open(file)
                    img_array = np.array(image)
                    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                except:
                    continue

                res = detect_image_fast(img_bgr, file.name)
                batch_results.append(res)

                total_count_all += res["total"]
                for k, v in res["count_dict"].items():
                    count_all[k] = count_all.get(k, 0) + v

            st.session_state.batch_results = batch_results
            st.session_state.batch_finished = True
            st.session_state.latest_count = count_all
            st.session_state.latest_total = total_count_all
            st.session_state.has_result = True

            status_text.text("✅ 批量检测完成，结果已自动保存到D盘")
            progress_bar.empty()

            # 自动生成汇总AI建议
            advice = get_ai_advice_sync(count_all, total_count_all)
            st.session_state.latest_advice = advice
            st.session_state.last_ai_gen_time = datetime.now()

        if st.session_state.batch_finished and st.session_state.batch_results:
            with batch_detail_box.container():
                st.metric("图片总数", len(st.session_state.batch_results))
                st.metric("草莓总数量", st.session_state.latest_total)
                
                st.write("**全部分类统计：**")
                for cls, cnt in st.session_state.latest_count.items():
                    st.write(f"- {cls}：{cnt} 个")

            with col_img:
                st.write("**检测结果预览（前9张）：**")
                preview_cols = st.columns(3)
                for idx, item in enumerate(st.session_state.batch_results[:9]):
                    with preview_cols[idx % 3]:
                        img_rgb = cv2.cvtColor(item["annotated_bgr"], cv2.COLOR_BGR2RGB)
                        st.image(img_rgb, caption=f"{item['file_name']}\n共{item['total']}个", use_column_width=True)

            ai_right_batch.info(st.session_state.latest_advice)

    # ---------- 模式3：视频检测 ----------
    elif source_type == "视频检测":
        with col_img:
            st.subheader("视频检测")
            uploaded_video = st.file_uploader(
                "上传草莓视频",
                type=["mp4", "avi", "mov", "mkv"]
            )

        with col_info:
            st.subheader("💡 AI种植建议")
            ai_right_video = st.empty()
            ai_right_video.caption("播放后自动按间隔生成建议")

            st.subheader("📊 实时检测")
            video_info_box = st.empty()

        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())
            tfile.close()

            cap = cv2.VideoCapture(tfile.name)
            frame_placeholder = st.empty()
            stop_btn = st.button("⏹ 停止检测", use_container_width=True)

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress_bar = st.progress(0)
            frame_count = 0
            frame_idx = 0

            last_detections = []
            last_count_dict = {}
            last_total = 0
            last_annotated_frame = None

            while cap.isOpened() and not stop_btn:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                frame_idx += 1
                progress_bar.progress(int(frame_count / total_frames * 100))

                if frame_idx % frame_skip == 0:
                    h, w = frame.shape[:2]
                    scale = INFER_WIDTH / w
                    infer_h = int(h * scale)
                    infer_frame = cv2.resize(frame, (INFER_WIDTH, infer_h))

                    results = model.predict(infer_frame, conf=conf_threshold, iou=iou_threshold)
                    annotated_frame = frame.copy()
                    annotator = Annotator(annotated_frame, line_width=2, font_size=0.5)

                    det_count = 0
                    count_dict = {}
                    detections = []
                    for result in results:
                        det_count = len(result.boxes)
                        for box in result.boxes:
                            xyxy = box.xyxy[0].cpu().numpy() / scale
                            cls_id = int(box.cls.item())
                            cls_name = class_names[cls_id]
                            label = f"{cls_name} {box.conf.item():.2f}"
                            count_dict[cls_name] = count_dict.get(cls_name, 0) + 1
                            detections.append({
                                "类别": cls_name,
                                "置信度": round(box.conf.item(), 2),
                                "左上角(x,y)": f"{int(xyxy[0])}, {int(xyxy[1])}",
                                "右下角(x,y)": f"{int(xyxy[2])}, {int(xyxy[3])}"
                            })
                            annotator.box_label(xyxy, label, color=colors(cls_id, True))
                    
                    last_detections = detections
                    last_count_dict = count_dict
                    last_total = det_count
                    last_annotated_frame = annotator.result()

                    st.session_state.latest_count = count_dict
                    st.session_state.latest_total = det_count
                    st.session_state.has_result = True

                    # 同步生成AI
                    now = datetime.now()
                    if auto_ai_enable and det_count > 0:
                        time_diff = (now - st.session_state.last_ai_gen_time).total_seconds()
                        if time_diff >= ai_interval:
                            advice = get_ai_advice_sync(count_dict, det_count)
                            st.session_state.latest_advice = advice
                            st.session_state.last_ai_gen_time = now

                if last_annotated_frame is not None:
                    frame_rgb = cv2.cvtColor(last_annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, use_column_width=True)
                else:
                    frame_placeholder.image(frame, use_column_width=True)

                video_info_box.write(f"当前帧检测到：{last_total} 个草莓")
                if st.session_state.latest_advice:
                    ai_right_video.info(st.session_state.latest_advice)

            cap.release()
            os.unlink(tfile.name)
            st.success("✅ 视频检测完成")

    # ---------- 模式4：摄像头实时检测 ----------
    elif source_type == "摄像头实时检测":
        with col_img:
            st.subheader("实时摄像头画面")
            run_camera = st.checkbox("✅ 开启摄像头实时检测", value=False)
            camera_placeholder = st.empty()

        with col_info:
            st.subheader("💡 AI种植建议")
            ai_right_cam = st.empty()
            ai_right_cam.caption("对准草莓后自动生成建议，首次需等待几秒")

            st.subheader("📊 实时数据")
            cam_info = st.empty()
            
            with st.expander("查看目标位置坐标", expanded=False):
                det_table_placeholder = st.empty()
                st.caption("坐标对应画面检测框，左上角为原点")

        if run_camera:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("无法打开摄像头，请检查设备权限和连接")
            else:
                frame_idx = 0
                last_detections = []
                last_count_dict = {}
                last_total = 0
                last_annotated_frame = None
                first_ai_done = False

                while run_camera:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("读取摄像头画面失败")
                        break

                    frame_idx += 1
                    if frame_idx % frame_skip == 0:
                        h, w = frame.shape[:2]
                        scale = INFER_WIDTH / w
                        infer_h = int(h * scale)
                        infer_frame = cv2.resize(frame, (INFER_WIDTH, infer_h))

                        results = model.predict(infer_frame, conf=conf_threshold, iou=iou_threshold)
                        annotated_frame = frame.copy()
                        annotator = Annotator(annotated_frame, line_width=2, font_size=0.5)

                        det_count = 0
                        count_dict = {}
                        detections = []
                        for result in results:
                            det_count = len(result.boxes)
                            for box in result.boxes:
                                xyxy = box.xyxy[0].cpu().numpy() / scale
                                cls_id = int(box.cls.item())
                                cls_name = class_names[cls_id]
                                label = f"{cls_name} {box.conf.item():.2f}"
                                count_dict[cls_name] = count_dict.get(cls_name, 0) + 1
                                detections.append({
                                    "类别": cls_name,
                                    "置信度": round(box.conf.item(), 2),
                                    "左上角(x,y)": f"{int(xyxy[0])}, {int(xyxy[1])}",
                                    "右下角(x,y)": f"{int(xyxy[2])}, {int(xyxy[3])}"
                                })
                                annotator.box_label(xyxy, label, color=colors(cls_id, True))
                        
                        last_detections = detections
                        last_count_dict = count_dict
                        last_total = det_count
                        last_annotated_frame = annotator.result()

                        st.session_state.latest_count = count_dict
                        st.session_state.latest_total = det_count
                        st.session_state.has_result = True

                        # 自动生成AI逻辑
                        now = datetime.now()
                        if auto_ai_enable and det_count > 0:
                            if not first_ai_done:
                                ai_right_cam.info("⏳ 正在生成首次建议，请稍候...")
                                advice = get_ai_advice_sync(count_dict, det_count)
                                st.session_state.latest_advice = advice
                                st.session_state.last_ai_gen_time = now
                                first_ai_done = True
                                ai_right_cam.info(advice)
                            else:
                                time_diff = (now - st.session_state.last_ai_gen_time).total_seconds()
                                if time_diff >= ai_interval:
                                    advice = get_ai_advice_sync(count_dict, det_count)
                                    st.session_state.latest_advice = advice
                                    st.session_state.last_ai_gen_time = now
                                    ai_right_cam.info(advice)

                    if last_annotated_frame is not None:
                        frame_rgb = cv2.cvtColor(last_annotated_frame, cv2.COLOR_BGR2RGB)
                        camera_placeholder.image(frame_rgb, use_column_width=True)
                    else:
                        camera_placeholder.image(frame, use_column_width=True)

                    cam_info.metric("当前画面草莓数", last_total)
                    if last_detections:
                        det_table_placeholder.dataframe(last_detections, use_container_width=True)

                    if first_ai_done and st.session_state.latest_advice:
                        ai_right_cam.info(st.session_state.latest_advice)

                cap.release()
                st.session_state.latest_advice = ""
                st.session_state.has_result = False

# ====================== 9. 数据统计页面 ======================
with tab_stats:
    st.subheader("📊 检测数据统计")
    
    if not st.session_state.history_list:
        st.info("暂无检测数据，完成图片检测后将自动统计")
    else:
        total_images = len(st.session_state.history_list)
        total_strawberries = sum([item["total"] for item in st.session_state.history_list])
        
        all_count = {}
        for item in st.session_state.history_list:
            for k, v in item["count"].items():
                all_count[k] = all_count.get(k, 0) + v
        
        col1, col2, col3 = st.columns(3)
        col1.metric("累计检测图片", total_images)
        col2.metric("累计检测草莓", total_strawberries)
        col3.metric("成熟度类别数", len(all_count))
        
        st.divider()
        
        col_chart1, col_chart2 = st.columns([1, 1])
        
        with col_chart1:
            st.markdown("**🍓 成熟度分类占比**")
            if all_count:
                pie_data = pd.DataFrame({
                    "类别": list(all_count.keys()),
                    "数量": list(all_count.values())
                })
                st.bar_chart(pie_data, x="类别", y="数量", color="#2E7D32")
        
        with col_chart2:
            st.markdown("**📈 历史检测数量趋势**")
            trend_data = pd.DataFrame({
                "检测时间": [item["time"] for item in reversed(st.session_state.history_list)],
                "草莓数量": [item["total"] for item in reversed(st.session_state.history_list)]
            })
            st.line_chart(trend_data, x="检测时间", y="草莓数量", color="#2E7D32")
        
        st.divider()
        st.markdown("**📋 历史检测明细**")
        history_df = pd.DataFrame([
            {
                "检测时间": item["time"],
                "草莓数量": item["total"],
                "分类详情": "、".join([f"{k}{v}个" for k, v in item["count"].items()])
            }
            for item in st.session_state.history_list
        ])
        st.dataframe(history_df, use_container_width=True)

# ====================== 10. 手动AI按钮响应 ======================
if generate_ai_btn:
    if not st.session_state.has_result:
        st.sidebar.warning("请先完成检测再生成建议")
    else:
        with st.spinner("正在生成详细建议..."):
            advice = get_ai_advice_sync(
                st.session_state.latest_count,
                st.session_state.latest_total
            )
            st.session_state.latest_advice = advice
            st.session_state.last_ai_gen_time = datetime.now()
            st.sidebar.success("建议已生成，显示在右侧信息区")

# ====================== 11. 导出报告响应 ======================
is_batch_mode = (source_type == "批量图片检测" and st.session_state.batch_finished)

if export_excel:
    if not st.session_state.has_result:
        st.sidebar.warning("请先完成检测再导出")
    else:
        excel_data = export_excel_report(is_batch=is_batch_mode)
        if excel_data:
            file_suffix = "批量汇总" if is_batch_mode else "单张"
            st.sidebar.download_button(
                label="📥 下载Excel报告",
                data=excel_data,
                file_name=f"草莓检测报告_{file_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

if export_txt:
    if not st.session_state.has_result:
        st.sidebar.warning("请先完成检测再导出")
    else:
        txt_data = export_txt_report(is_batch=is_batch_mode)
        if txt_data:
            file_suffix = "批量汇总" if is_batch_mode else "单张"
            st.sidebar.download_button(
                label="📥 下载文本报告",
                data=txt_data,
                file_name=f"草莓检测报告_{file_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )

# ====================== 12. 底部说明 ======================
st.divider()
st.caption(f"基于 YOLOv8 草莓成熟度检测模型 | 结果图自动保存至：{SAVE_DIR} | Web 版由 Streamlit 驱动 | AI 能力由火山引擎豆包大模型提供")
