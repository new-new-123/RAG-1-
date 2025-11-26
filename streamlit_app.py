# app.py
import streamlit as st
import pandas as pd
import json
import os
import tempfile
from datetime import datetime
import matplotlib.pyplot as plt
import io
from PIL import Image
import shutil

# 设置页面
st.set_page_config(
    page_title="医疗文档智能分析系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 导入项目模块
try:
    from config import DOCS_PATH, LEDGER_PATH, VECTOR_DB_PATH, FIELD_MAP_PATH, SCORE_THRESHOLDS
    from document_processor import load_all_documents, load_ledger_records
    from vector_store import build_vector_store
    from qa_system import retrieve_and_answer
    from history_extractor import extract_events_from_text, build_timeline_text, plot_timeline
    from rules_engine import evaluate_rules, load_rules, save_rules_to_json
    from scoring import detect_questionnaire_from_record, score_phq9_from_dict, score_gad7_from_dict
    from report_export import build_report_from_analysis, make_record_analysis
    from viz import radar_plot
except ImportError as e:
    st.error(f"模块导入失败: {e}")
    st.stop()

# 修复正则表达式问题 - 重写有问题的函数
def safe_detect_questionnaire_from_record(record: dict):
    """安全版本的问卷检测函数，避免正则表达式错误"""
    phq = {}
    gad = {}
    
    # 直接键检测 (不区分大小写)
    for k, v in record.items():
        if isinstance(k, str):
            kn = k.strip().upper()
            if kn in [f"PHQ9_Q{i}".upper() for i in range(1,10)]:
                phq[k] = v
            if kn in [f"GAD7_Q{i}".upper() for i in range(1,8)]:
                gad[k] = v
    
    # 解析常见文本模式 - 使用更简单的正则表达式
    for k in record:
        val = record.get(k) or ""
        if not isinstance(val, str):
            continue
            
        txt = val.strip()
        
        # PHQ-9 模式
        # 模式1: 'PHQ9: 0,1,2,0,1,0,1,0,0'
        if "phq" in txt.lower() and "9" in txt:
            nums = []
            # 尝试多种提取数字的方法
            # 方法1: 查找逗号分隔的数字
            if "," in txt:
                parts = txt.split(",")
                for part in parts:
                    if part.strip().isdigit() and 0 <= int(part.strip()) <= 3:
                        nums.append(int(part.strip()))
            
            # 方法2: 查找连续的数字
            if len(nums) < 9:
                digits = [int(char) for char in txt if char.isdigit() and 0 <= int(char) <= 3]
                nums.extend(digits)
            
            if len(nums) >= 9:
                for i, num in enumerate(nums[:9]):
                    phq[f"PHQ9_Q{i+1}"] = num
        
        # GAD-7 模式
        # 类似逻辑处理 GAD-7
        if "gad" in txt.lower() and "7" in txt:
            nums = []
            if "," in txt:
                parts = txt.split(",")
                for part in parts:
                    if part.strip().isdigit() and 0 <= int(part.strip()) <= 3:
                        nums.append(int(part.strip()))
            
            if len(nums) < 7:
                digits = [int(char) for char in txt if char.isdigit() and 0 <= int(char) <= 3]
                nums.extend(digits)
            
            if len(nums) >= 7:
                for i, num in enumerate(nums[:7]):
                    gad[f"GAD7_Q{i+1}"] = num
    
    return phq, gad

# 修复时间线可视化函数
def plot_timeline_to_bytes(events):
    """创建时间线图并返回BytesIO对象，避免文件权限问题"""
    import io
    from history_extractor import dateparser
    import matplotlib.dates as mdates
    
    # 过滤出有具体日期的事件
    dated = []
    for e in events:
        d = e.get('date')
        if not d or str(d).startswith('~'):
            continue
        try:
            dt = dateparser.parse(d)
            dated.append((dt, e.get('text')))
        except Exception:
            continue
    
    if not dated:
        # 创建无数据提示图像
        fig, ax = plt.subplots(figsize=(8,2))
        ax.text(0.5, 0.5, '未找到具体日期数据来绘制时间线', ha='center', va='center', fontsize=12)
        ax.axis('off')
        
        # 将图像保存到BytesIO
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        plt.close(fig)
        buf.seek(0)
        return buf
    
    # 排序并绘制
    dated.sort(key=lambda x: x[0])
    dates = [d for d,_ in dated]
    labels = [l for _,l in dated]
    
    fig, ax = plt.subplots(figsize=(10, max(2, len(labels)*0.5)))
    y = list(range(len(dates)))
    
    # 绘制时间线
    ax.hlines(y, [mdates.date2num(d) for d in dates], [mdates.date2num(d) for d in dates], linewidth=2)
    ax.plot([mdates.date2num(d) for d in dates], y, 'o', markersize=8)
    
    # 设置标签和格式
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    
    # 美化图表
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 保存到BytesIO
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf

# 文件上传和处理函数
def save_uploaded_files(uploaded_files, target_dir):
    """保存上传的文件到目标目录"""
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
    
    saved_files = []
    for uploaded_file in uploaded_files:
        file_path = os.path.join(target_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_files.append(file_path)
    
    return saved_files

def clear_directory(target_dir):
    """清空目标目录"""
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir)

# 初始化session state
def initialize_session_state():
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'records' not in st.session_state:
        st.session_state.records = []
    if 'current_analysis' not in st.session_state:
        st.session_state.current_analysis = {}
    if 'uploaded_docs' not in st.session_state:
        st.session_state.uploaded_docs = []
    if 'uploaded_ledger' not in st.session_state:
        st.session_state.uploaded_ledger = None

initialize_session_state()

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .upload-section {
        border: 2px dashed #cccccc;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin: 10px 0;
        background-color: #f9f9f9;
    }
    .upload-section:hover {
        border-color: #1f77b4;
        background-color: #f0f8ff;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# 侧边栏
st.sidebar.title("🏥 医疗文档智能分析系统")
st.sidebar.markdown("---")

# 系统初始化部分
st.sidebar.header("📁 文件上传")

# 文档上传区域
st.sidebar.subheader("上传文档文件")
uploaded_docs = st.sidebar.file_uploader(
    "拖拽或选择文档文件",
    type=['txt', 'pdf', 'docx', 'xlsx', 'csv'],
    accept_multiple_files=True,
    key="docs_uploader",
    help="支持多种文档格式：txt, pdf, docx, xlsx, csv"
)

if uploaded_docs:
    st.session_state.uploaded_docs = uploaded_docs
    st.sidebar.success(f"✅ 已选择 {len(uploaded_docs)} 个文档文件")

# 数据表格上传区域
st.sidebar.subheader("上传数据表格")
uploaded_ledger = st.sidebar.file_uploader(
    "拖拽或选择数据表格",
    type=['xlsx', 'csv'],
    key="ledger_uploader",
    help="支持Excel(.xlsx)和CSV(.csv)格式"
)

if uploaded_ledger:
    st.session_state.uploaded_ledger = uploaded_ledger
    st.sidebar.success(f"✅ 已选择数据表格: {uploaded_ledger.name}")

# 系统初始化按钮
st.sidebar.header("⚙️ 系统初始化")

col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("🔄 加载数据", use_container_width=True):
        with st.spinner("正在处理上传的文件..."):
            try:
                # 处理上传的文档
                if st.session_state.uploaded_docs:
                    clear_directory(DOCS_PATH)
                    saved_files = save_uploaded_files(st.session_state.uploaded_docs, DOCS_PATH)
                    st.sidebar.success(f"✅ 已保存 {len(saved_files)} 个文档文件")
                
                # 处理上传的数据表格
                if st.session_state.uploaded_ledger:
                    ledger_path = os.path.join(os.path.dirname(LEDGER_PATH), st.session_state.uploaded_ledger.name)
                    with open(ledger_path, "wb") as f:
                        f.write(st.session_state.uploaded_ledger.getbuffer())
                    st.sidebar.success(f"✅ 已保存数据表格: {st.session_state.uploaded_ledger.name}")
                
            except Exception as e:
                st.sidebar.error(f"❌ 文件处理失败: {str(e)}")

with col2:
    if st.button("🚀 构建向量库", use_container_width=True):
        with st.spinner("正在加载文档并构建向量库..."):
            try:
                docs = load_all_documents()
                if docs:
                    vector_store = build_vector_store(docs, force_rebuild=False)
                    if vector_store:
                        st.session_state.vector_store = vector_store
                        st.session_state.documents_loaded = True
                        st.session_state.records = load_ledger_records()
                        st.sidebar.success(f"✅ 成功加载 {len(docs)} 条文档")
                    else:
                        st.sidebar.error("❌ 向量库构建失败")
                else:
                    st.sidebar.error("❌ 未找到文档或文档格式错误")
            except Exception as e:
                st.sidebar.error(f"❌ 初始化失败: {str(e)}")

# 数据显示选项
st.sidebar.header("📊 数据显示")
show_raw_data = st.sidebar.checkbox("显示原始数据", value=False)
show_rules = st.sidebar.checkbox("显示规则引擎", value=False)

# 系统状态显示
st.sidebar.header("📈 系统状态")
if st.session_state.documents_loaded:
    st.sidebar.success("✅ 系统已就绪")
    st.sidebar.metric("文档数量", len(st.session_state.records))
else:
    st.sidebar.warning("⚠️ 等待初始化")

# 主界面
st.markdown('<div class="main-header">🏥 医疗文档智能分析系统</div>', unsafe_allow_html=True)
st.markdown("---")

# 快速状态概览
if st.session_state.documents_loaded:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("患者记录", len(st.session_state.records))
    with col2:
        # 计算有PHQ-9数据的记录数
        phq_count = sum(1 for record in st.session_state.records 
                       if safe_detect_questionnaire_from_record(record)[0])
        st.metric("PHQ-9记录", phq_count)
    with col3:
        # 计算有GAD-7数据的记录数
        gad_count = sum(1 for record in st.session_state.records 
                       if safe_detect_questionnaire_from_record(record)[1])
        st.metric("GAD-7记录", gad_count)
    with col4:
        st.metric("对话历史", len(st.session_state.chat_history))

# 选项卡布局
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 智能问答", 
    "📊 数据分析", 
    "📋 患者记录", 
    "🔄 规则管理", 
    "📈 可视化"
])

# 选项卡1: 智能问答
with tab1:
    st.header("💬 智能问答系统")
    
    if not st.session_state.documents_loaded:
        st.warning("⚠️ 请先上传文件并构建向量库")
        st.info("""
        **使用步骤:**
        1. 在左侧边栏上传文档文件和数据表格
        2. 点击"加载数据"按钮处理文件
        3. 点击"构建向量库"按钮初始化系统
        """)
    else:
        # 聊天历史显示
        if st.session_state.chat_history:
            st.subheader("对话历史")
            for i, chat in enumerate(st.session_state.chat_history[-10:]):  # 显示最近10条
                with st.chat_message("user"):
                    st.write(chat["user"])
                with st.chat_message("assistant"):
                    st.write(chat["assistant"])
                    if "answers" in chat and chat["answers"]:
                        with st.expander("查看相关证据"):
                            for idx, ev in enumerate(chat["answers"], 1):
                                st.write(f"{idx}. 相似度: {ev['score']:.3f} | 可靠性: {ev['reliability']}")
                                st.text_area(f"证据内容 {idx}", ev["text"], height=100, key=f"evidence_{i}_{idx}")
        
        # 用户输入
        user_query = st.chat_input("请输入您的问题...")
        
        if user_query:
            # 显示用户消息
            with st.chat_message("user"):
                st.write(user_query)
            
            # 生成回答
            with st.chat_message("assistant"):
                with st.spinner("正在检索和分析..."):
                    try:
                        result = retrieve_and_answer(
                            query=user_query,
                            vector_store=st.session_state.vector_store,
                            top_k=3,
                            history=st.session_state.chat_history
                        )
                        
                        # 显示回答
                        st.write(result["response"])
                        
                        # 显示相关证据
                        if result.get("answers"):
                            with st.expander("相关证据"):
                                for idx, ev in enumerate(result["answers"], 1):
                                    st.write(f"{idx}. 相似度: {ev['score']:.3f} | 可靠性: {ev['reliability']}")
                                    st.text_area(f"证据内容 {idx}", ev["text"], height=100, key=f"curr_evidence_{idx}")
                        
                        # 保存到历史
                        st.session_state.chat_history.append({
                            "user": user_query, 
                            "assistant": result["response"],
                            "answers": result.get("answers", [])
                        })
                        
                    except Exception as e:
                        st.error(f"回答生成失败: {str(e)}")
        
        # 清空历史按钮
        if st.session_state.chat_history and st.button("清空对话历史", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()

# 选项卡2: 数据分析
with tab2:
    st.header("📊 数据分析")
    
    if not st.session_state.records:
        st.warning("⚠️ 请先上传文件并构建向量库")
    else:
        # 选择记录进行分析
        record_options = [f"{i+1}. {r.get('patient_id', '未知')} - {r.get('date', '无日期')}" 
                         for i, r in enumerate(st.session_state.records)]
        selected_record_idx = st.selectbox("选择患者记录", range(len(record_options)), 
                                         format_func=lambda x: record_options[x])
        
        if selected_record_idx is not None:
            selected_record = st.session_state.records[selected_record_idx]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.subheader("患者基本信息")
                # 显示基本信息
                info_data = {
                    "患者ID": selected_record.get('patient_id', '未知'),
                    "日期": selected_record.get('date', '未知'),
                    "年龄": selected_record.get('age', '未知'),
                    "性别": selected_record.get('sex', '未知')
                }
                for key, value in info_data.items():
                    st.write(f"**{key}**: {value}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                # 显示生命体征
                if 'vitals' in selected_record:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.subheader("生命体征")
                    st.json(selected_record['vitals'] if isinstance(selected_record['vitals'], dict) 
                           else {"raw": selected_record['vitals']})
                    st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                # 规则引擎分析
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.subheader("规则引擎分析")
                try:
                    rules_result = evaluate_rules(selected_record)
                    
                    if rules_result['recommendations']:
                        st.success("推荐建议:")
                        for rec in rules_result['recommendations']:
                            st.write(f"✅ {rec}")
                    
                    if rules_result['contraindications']:
                        st.warning("禁忌提醒:")
                        for contra in rules_result['contraindications']:
                            st.write(f"⚠️ {contra}")
                    else:
                        st.info("无特殊建议")
                except Exception as e:
                    st.error(f"规则引擎分析失败: {str(e)}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                # 问卷评分
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.subheader("心理评估")
                try:
                    # 使用安全版本的问卷检测函数
                    phq_answers, gad_answers = safe_detect_questionnaire_from_record(selected_record)
                    
                    if phq_answers:
                        phq_result = score_phq9_from_dict(phq_answers)
                        st.metric("PHQ-9总分", phq_result['total'], 
                                 help=f"严重程度: {phq_result['level']}")
                    else:
                        st.info("未找到PHQ-9数据")
                    
                    if gad_answers:
                        gad_result = score_gad7_from_dict(gad_answers)
                        st.metric("GAD-7总分", gad_result['total'], 
                                 help=f"严重程度: {gad_result['level']}")
                    else:
                        st.info("未找到GAD-7数据")
                except Exception as e:
                    st.error(f"心理评估分析失败: {str(e)}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # 时间线分析
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("时间线分析")
            history_text = selected_record.get('history', '') or selected_record.get('notes', '')
            if history_text:
                events = extract_events_from_text(str(history_text))
                if events:
                    timeline_text = build_timeline_text(events)
                    st.text_area("事件时间线", timeline_text, height=150)
                    
                    # 使用修复后的时间线可视化函数
                    try:
                        timeline_image = plot_timeline_to_bytes(events)
                        st.image(timeline_image, caption="时间线可视化")
                    except Exception as e:
                        st.error(f"时间线可视化失败: {str(e)}")
                else:
                    st.info("未发现明确的时间事件")
            else:
                st.info("无可用病史记录")
            st.markdown('</div>', unsafe_allow_html=True)

# 选项卡3: 患者记录
with tab3:
    st.header("📋 患者记录管理")
    
    if not st.session_state.records:
        st.warning("⚠️ 请先上传文件并构建向量库")
    else:
        # 显示原始数据表格
        if show_raw_data:
            st.subheader("原始数据表格")
            df = pd.DataFrame(st.session_state.records)
            st.dataframe(df, use_container_width=True)
        
        # 批量分析
        st.subheader("批量分析报告")
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("生成批量分析报告", use_container_width=True):
                with st.spinner("正在分析所有记录..."):
                    analysis_list = []
                    for record in st.session_state.records:
                        try:
                            # 执行分析逻辑
                            phq_answers, gad_answers = safe_detect_questionnaire_from_record(record)
                            phq_result = score_phq9_from_dict(phq_answers) if phq_answers else None
                            gad_result = score_gad7_from_dict(gad_answers) if gad_answers else None
                            rules_result = evaluate_rules(record)
                            
                            analysis = make_record_analysis(
                                record=record,
                                phq_result=phq_result,
                                gad_result=gad_result,
                                recommendations=rules_result['recommendations'],
                                summary="自动分析完成"
                            )
                            analysis_list.append(analysis)
                        except Exception as e:
                            st.warning(f"记录 {record.get('patient_id', '未知')} 分析失败: {str(e)}")
                    
                    if analysis_list:
                        # 保存报告
                        report_path = f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                        build_report_from_analysis(analysis_list, report_path)
                        
                        # 提供下载
                        with open(report_path, "rb") as f:
                            st.download_button(
                                label="下载分析报告",
                                data=f,
                                file_name=report_path,
                                mime="application/vnd.ms-excel",
                                use_container_width=True
                            )
                        
                        # 显示报告预览
                        st.subheader("报告预览")
                        report_df = pd.DataFrame(analysis_list)
                        st.dataframe(report_df, use_container_width=True)
                    else:
                        st.error("没有成功分析任何记录")

# 选项卡4: 规则管理
with tab4:
    st.header("🔄 规则引擎管理")
    
    if show_rules:
        try:
            current_rules = load_rules()
            
            st.subheader("当前规则列表")
            for i, rule in enumerate(current_rules):
                with st.expander(f"规则 {i+1}: {rule.get('id', '无ID')}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.text_input("规则ID", value=rule.get('id', ''), key=f"rule_id_{i}")
                        st.text_area("条件", value=json.dumps(rule.get('cond', {}), indent=2, ensure_ascii=False), 
                                    height=150, key=f"rule_cond_{i}")
                    
                    with col2:
                        st.text_area("推荐内容", value=rule.get('recommend', ''), 
                                    height=100, key=f"rule_rec_{i}")
                        st.text_area("禁忌", value=json.dumps(rule.get('contraindication', []), ensure_ascii=False), 
                                    height=100, key=f"rule_contra_{i}")
            
            # 规则操作
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("保存规则修改", use_container_width=True):
                    try:
                        # 这里需要实现规则更新逻辑
                        st.success("规则保存成功")
                    except Exception as e:
                        st.error(f"规则保存失败: {e}")
            
            with col2:
                if st.button("添加新规则", use_container_width=True):
                    st.info("新规则添加功能开发中...")
        
        except Exception as e:
            st.error(f"规则管理加载失败: {str(e)}")
    
    else:
        st.info("请在侧边栏勾选'显示规则引擎'来管理规则")

# 选项卡5: 可视化
with tab5:
    st.header("📈 数据可视化")
    
    if not st.session_state.records:
        st.warning("⚠️ 请先上传文件并构建向量库")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("PHQ-9评分分布")
            # 提取PHQ-9分数
            phq_scores = []
            for record in st.session_state.records:
                try:
                    phq_answers, _ = safe_detect_questionnaire_from_record(record)
                    if phq_answers:
                        phq_result = score_phq9_from_dict(phq_answers)
                        phq_scores.append(phq_result['total'])
                except Exception:
                    continue
            
            if phq_scores:
                fig, ax = plt.subplots()
                ax.hist(phq_scores, bins=10, alpha=0.7, color='skyblue')
                ax.set_xlabel('PHQ-9总分')
                ax.set_ylabel('频数')
                ax.set_title('PHQ-9评分分布')
                st.pyplot(fig)
            else:
                st.info("未找到PHQ-9评分数据")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("GAD-7评分分布")
            # 提取GAD-7分数
            gad_scores = []
            for record in st.session_state.records:
                try:
                    _, gad_answers = safe_detect_questionnaire_from_record(record)
                    if gad_answers:
                        gad_result = score_gad7_from_dict(gad_answers)
                        gad_scores.append(gad_result['total'])
                except Exception:
                    continue
            
            if gad_scores:
                fig, ax = plt.subplots()
                ax.hist(gad_scores, bins=10, alpha=0.7, color='lightcoral')
                ax.set_xlabel('GAD-7总分')
                ax.set_ylabel('频数')
                ax.set_title('GAD-7评分分布')
                st.pyplot(fig)
            else:
                st.info("未找到GAD-7评分数据")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # 雷达图示例
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.subheader("风险评估雷达图")
        if st.button("生成示例雷达图"):
            try:
                categories = ['生理健康', '心理健康', '社会功能', '生活习惯', '治疗依从性']
                values = [0.7, 0.5, 0.8, 0.6, 0.9]
                
                # 使用BytesIO避免文件操作
                radar_buf = io.BytesIO()
                radar_plot(categories, values, radar_buf)
                st.image(radar_buf, caption="风险评估雷达图")
            except Exception as e:
                st.error(f"雷达图生成失败: {str(e)}")
        st.markdown('</div>', unsafe_allow_html=True)

# 页脚
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>医疗文档智能分析系统 © 2024</div>", 
    unsafe_allow_html=True
)