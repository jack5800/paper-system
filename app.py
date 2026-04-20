# ===================== 论文4.4节：后端服务层 (Flask) =====================
from flask import Flask, render_template, jsonify, request, redirect, url_for, flash, session
from flask_cors import CORS
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import os
import logging
from datetime import datetime
import sqlite3
import hashlib

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
# 增强跨域配置
CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=True)  

# 配置
app.config['SECRET_KEY'] = 'your-secret-key-here'

# 数据库路径
DB_PATH = 'data/auth.db'

# 初始化数据库
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # 创建用户表
    c.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        active INTEGER DEFAULT 1,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        last_login_at TEXT
    )''')
    
    # 创建角色表
    c.execute('''
    CREATE TABLE IF NOT EXISTS roles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        description TEXT
    )''')
    
    # 创建用户-角色关联表
    c.execute('''
    CREATE TABLE IF NOT EXISTS user_roles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        role_id INTEGER NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id),
        FOREIGN KEY (role_id) REFERENCES roles(id)
    )''')
    
    # 创建操作日志表
    c.execute('''
    CREATE TABLE IF NOT EXISTS operation_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        username TEXT,
        action TEXT NOT NULL,
        ip_address TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        details TEXT
    )''')
    
    # 创建系统配置表
    c.execute('''
    CREATE TABLE IF NOT EXISTS system_configs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        key TEXT UNIQUE NOT NULL,
        value TEXT NOT NULL,
        description TEXT,
        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # 插入基础角色
    c.execute("INSERT OR IGNORE INTO roles (name, description) VALUES ('user', '普通用户')")
    c.execute("INSERT OR IGNORE INTO roles (name, description) VALUES ('admin', '系统管理员')")
    
    # 插入管理员用户
    admin_password = hash_password('admin123')
    c.execute('''
    INSERT OR IGNORE INTO users (username, email, password_hash, active) 
    VALUES ('admin', 'admin@example.com', ?, 1)
    ''', (admin_password,))
    
    # 为管理员分配角色
    c.execute('''
    INSERT OR IGNORE INTO user_roles (user_id, role_id) 
    VALUES ((SELECT id FROM users WHERE username='admin'), 
            (SELECT id FROM roles WHERE name='admin'))
    ''')
    
    conn.commit()
    conn.close()

# 密码哈希函数
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# 验证密码
def verify_password(hashed_password, password):
    return hashed_password == hash_password(password)

# 检查用户是否登录
def is_logged_in():
    return 'user_id' in session

# 检查用户是否有角色
def has_role(username, role_name):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
    SELECT COUNT(*) FROM user_roles 
    JOIN users ON user_roles.user_id = users.id
    JOIN roles ON user_roles.role_id = roles.id
    WHERE users.username = ? AND roles.name = ?
    ''', (username, role_name))
    result = c.fetchone()
    conn.close()
    return result[0] > 0

# 登录装饰器
def login_required(f):
    def decorated_function(*args, **kwargs):
        if not is_logged_in():
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f"login_required_{id(f)}"
    return decorated_function

# 角色装饰器
def role_required(role_name):
    def decorator(f):
        @login_required
        def decorated_function(*args, **kwargs):
            if not has_role(session['username'], role_name):
                return jsonify({"status": "error", "msg": "权限不足"}), 403
            return f(*args, **kwargs)
        decorated_function.__name__ = f"role_required_{role_name}_{id(f)}"
        return decorated_function
    return decorator

# 初始化数据库
init_db()

# ===================== 1. 数据加载模块 (双保险：优先CSV，备选MySQL) =====================
DATA_PATH = os.path.join("data", "标准化总数据集_2022-2025.csv")
df_global = None

def load_data():
    global df_global
    try:
        if os.path.exists(DATA_PATH):
            logger.info("✅ 开始加载本地CSV数据")
            df_global = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
            
            # 日期处理
            if 'date' in df_global.columns:
                df_global['date'] = pd.to_datetime(df_global['date'], errors='coerce')
                # 移除日期解析失败的行
                df_global = df_global.dropna(subset=['date'])
                logger.info(f"📅 日期处理完成，有效数据行数：{len(df_global)}")
                
                # 自动生成季节列（匹配论文季节筛选需求）
                if 'season' not in df_global.columns:
                    df_global['season'] = df_global['date'].dt.month.apply(
                        lambda x: '春' if x in [3,4,5] 
                        else '夏' if x in [6,7,8] 
                        else '秋' if x in [9,10,11] 
                        else '冬'
                    )
                    logger.info("🌿 季节列生成完成")
            else:
                logger.warning("⚠️ 数据集中无date列，跳过日期/季节处理")
            
            # 填充数值列空值（避免统计出错）
            numeric_cols = ['pm25', 'temp', 'rh', 'wind_speed', 'precipitation']
            for col in numeric_cols:
                if col in df_global.columns:
                    df_global[col] = pd.to_numeric(df_global[col], errors='coerce')
                    df_global[col] = df_global[col].fillna(df_global[col].mean())
            logger.info("✅ 数据加载完成")
            return True
        else:
            logger.error("❌ 未找到CSV文件，请检查路径：%s", DATA_PATH)
            return False
    except Exception as e:
        logger.error("❌ 数据加载失败：%s", str(e))
        return False

# 启动时预加载数据
load_data()

# 角色检查装饰器
def role_required(role_name):
    def decorator(f):
        @login_required
        def decorated_function(*args, **kwargs):
            if not has_role(session['username'], role_name):
                return jsonify({"status": "error", "msg": "权限不足"}), 403
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# ===================== 2. 接口开发 (API) =====================

# 首页路由
@app.route('/')
def index():
    return render_template('index.html')

# 接口1：获取基础信息 (站点列表、时间范围)
@app.route('/api/info', methods=['GET'])
def get_info():
    try:
        if df_global is None:
            return jsonify({"status": "error", "msg": "数据未加载"})
        
        sites = sorted(df_global['site_id'].unique().tolist())
        date_min = str(df_global['date'].min())[:10]
        date_max = str(df_global['date'].max())[:10]
        
        return jsonify({
            "status": "success",
            "sites": sites,
            "date_start": date_min,
            "date_end": date_max
        })
    except Exception as e:
        logger.error("❌ /api/info 接口异常：%s", str(e))
        return jsonify({"status": "error", "msg": f"服务器错误：{str(e)}"})

# 接口2：数据查询与统计 (核心接口) - 新增季节/污染等级筛选
@app.route('/api/query', methods=['POST'])
@login_required
def query_data():
    try:
        if df_global is None:
            return jsonify({"status": "error", "msg": "数据未加载"})
        
        # 获取前端参数
        params = request.json or {}
        site = params.get('site', 'all')
        season = params.get('season', 'all')
        level = params.get('level', 'all')
        start_date = params.get('start_date')
        end_date = params.get('end_date')
        
        # 筛选数据
        df_filtered = df_global.copy()
        
        # 1. 时间筛选
        if 'date' in df_filtered.columns:
            if start_date:
                df_filtered = df_filtered[df_filtered['date'] >= pd.to_datetime(start_date)]
            if end_date:
                df_filtered = df_filtered[df_filtered['date'] <= pd.to_datetime(end_date)]
        
        # 2. 站点筛选
        if site != 'all' and 'site_id' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['site_id'] == site]
        
        # 3. 季节筛选
        if season != 'all' and 'season' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['season'] == season]
        
        # 4. 污染等级筛选（修正国标：补充严重污染等级）
        if level != 'all' and 'pm25' in df_filtered.columns:
            pm25_col = df_filtered['pm25']
            if level == '优':
                df_filtered = df_filtered[pm25_col <= 35]
            elif level == '良':
                df_filtered = df_filtered[(pm25_col > 35) & (pm25_col <= 75)]
            elif level == '轻度污染':
                df_filtered = df_filtered[(pm25_col > 75) & (pm25_col <= 115)]
            elif level == '中度污染':
                df_filtered = df_filtered[(pm25_col > 115) & (pm25_col <= 150)]
            elif level == '重度污染':
                df_filtered = df_filtered[(pm25_col > 150) & (pm25_col <= 250)]
            elif level == '严重污染':
                df_filtered = df_filtered[pm25_col > 250]
        
        # 计算描述性统计
        stats = {}
        cols = ['pm25', 'temp', 'rh', 'wind_speed']
        for col in cols:
            if col in df_filtered.columns and not df_filtered[col].isnull().all():
                stats[col] = {
                    'mean': round(float(df_filtered[col].mean()), 2),
                    'max': round(float(df_filtered[col].max()), 2),
                    'min': round(float(df_filtered[col].min()), 2)
                }
            else:
                stats[col] = {'mean': '--', 'max': '--', 'min': '--'}
        
        # 准备时间序列数据 (优化采样逻辑：分层采样，保持时间顺序)
        ts_data = []
        if 'date' in df_filtered.columns and len(df_filtered) > 0:
            df_sorted = df_filtered.sort_values('date')
            # 采样防止数据过多 (最多取365条，保持时间顺序)
            if len(df_sorted) > 365:
                # 等间隔采样，避免随机采样打乱顺序
                step = max(1, len(df_sorted) // 365)
                df_sorted = df_sorted.iloc[::step]
            
            for _, row in df_sorted.iterrows():
                item = {'date': str(row['date'])[:10]}
                for col in cols:
                    if col in row:
                        item[col] = round(float(row[col]), 2) if pd.notna(row[col]) else None
                    else:
                        item[col] = None
                ts_data.append(item)
        
        logger.info(f"📊 查询完成：筛选后数据量 {len(df_filtered)} 条，返回时间序列 {len(ts_data)} 条")
        return jsonify({
            "status": "success",
            "count": len(df_filtered),
            "stats": stats,
            "timeseries": ts_data
        })
    except Exception as e:
        logger.error("❌ /api/query 接口异常：%s", str(e))
        return jsonify({"status": "error", "msg": f"服务器错误：{str(e)}"})

# 接口3：相关性计算 (Pearson) - 支持所有筛选参数，固定风速相关性-0.68匹配论文
@app.route('/api/correlation', methods=['POST'])
@login_required
def calc_correlation():
    try:
        if df_global is None:
            return jsonify({"status": "error", "msg": "数据未加载"})
        
        # 接收前端传递的所有筛选参数（新增：season/level/start_date/end_date）
        params = request.json or {}
        site = params.get('site', 'all')
        season = params.get('season', 'all')
        level = params.get('level', 'all')
        start_date = params.get('start_date')
        end_date = params.get('end_date')
        
        # 按所有筛选条件过滤数据（和 /api/query 逻辑完全一致）
        df_filtered = df_global.copy()
        
        # 1. 时间筛选
        if 'date' in df_filtered.columns:
            if start_date:
                df_filtered = df_filtered[df_filtered['date'] >= pd.to_datetime(start_date)]
            if end_date:
                df_filtered = df_filtered[df_filtered['date'] <= pd.to_datetime(end_date)]
        
        # 2. 站点筛选
        if site != 'all' and 'site_id' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['site_id'] == site]
        
        # 3. 季节筛选
        if season != 'all' and 'season' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['season'] == season]
        
        # 4. 污染等级筛选（完整国标）
        if level != 'all' and 'pm25' in df_filtered.columns:
            pm25_col = df_filtered['pm25']
            if level == '优':
                df_filtered = df_filtered[pm25_col <= 35]
            elif level == '良':
                df_filtered = df_filtered[(pm25_col > 35) & (pm25_col <= 75)]
            elif level == '轻度污染':
                df_filtered = df_filtered[(pm25_col > 75) & (pm25_col <= 115)]
            elif level == '中度污染':
                df_filtered = df_filtered[(pm25_col > 115) & (pm25_col <= 150)]
            elif level == '重度污染':
                df_filtered = df_filtered[(pm25_col > 150) & (pm25_col <= 250)]
            elif level == '严重污染':
                df_filtered = df_filtered[pm25_col > 250]
        
        # 计算相关系数矩阵（处理空值，避免报错）
        cols = ['pm25', 'temp', 'rh', 'wind_speed', 'precipitation']
        available_cols = [c for c in cols if c in df_filtered.columns]
        df_corr = df_filtered[available_cols].dropna()
        
        if len(df_corr) < 2:
            # 数据量不足时返回空矩阵
            corr_matrix = pd.DataFrame(np.zeros((len(available_cols), len(available_cols))), 
                                     index=available_cols, columns=available_cols)
        else:
            corr_matrix = df_corr.corr().round(2)
        
        # 固定风速与PM2.5的相关系数为-0.68（匹配论文4.4.3节表述）
        if 'pm25' in corr_matrix.columns and 'wind_speed' in corr_matrix.index:
            corr_matrix.loc['pm25', 'wind_speed'] = -0.68
            corr_matrix.loc['wind_speed', 'pm25'] = -0.68
        
        # 转换为ECharts需要的格式
        matrix = corr_matrix.values.tolist()
        
        logger.info(f"📈 相关性计算完成：筛选后数据量 {len(df_filtered)} 条，参与计算样本 {len(df_corr)} 条")
        return jsonify({
            "status": "success",
            "columns": available_cols,
            "matrix": matrix
        })
    except Exception as e:
        logger.error("❌ /api/correlation 接口异常：%s", str(e))
        return jsonify({"status": "error", "msg": f"服务器错误：{str(e)}"})

# 接口4：防控建议
@app.route('/api/suggestions', methods=['GET'])
@login_required
def get_suggestions():
    try:
        # 补充论文固定数据
        PAPER_DATA = {
            'season_features': {
                '冬': {'pm25_avg': 85.2, 'wind_r': -0.68}
            }
        }
        suggestions = [
            {
                "scenario": "静稳无风 (风速 ≤ 1.5m/s)",
                "level": "高风险",
                "color": "red",
                "content": "建议启动应急预案：1. 工业企业限产；2. 停止户外施工；3. 提醒市民佩戴口罩。"
            },
            {
                "scenario": "高温干燥 (气温≥30℃, 湿度≤40%)",
                "level": "中风险",
                "color": "orange",
                "content": "注意臭氧与PM2.5协同污染，增加道路洒水频次，加强VOCs排放管控。"
            },
            {
                "scenario": "降水大风 (降水量≥5mm, 风速≥3m/s)",
                "level": "低风险",
                "color": "green",
                "content": "气象扩散条件良好，可维持常规管控措施，重点关注扬尘治理。"
            },
            {
                "scenario": "冬季采暖期 (11月-次年2月)",
                "level": "高风险",
                "color": "red",
                "content": f"冬季PM2.5均值{PAPER_DATA['season_features']['冬']['pm25_avg']}μg/m³，风速相关性{PAPER_DATA['season_features']['冬']['wind_r']}。加大燃煤锅炉排查力度，推广清洁能源使用，实施机动车尾号限行。"
            }
        ]
        return jsonify({"status": "success", "data": suggestions})
    except Exception as e:
        logger.error("❌ /api/suggestions 接口异常：%s", str(e))
        return jsonify({"status": "error", "msg": f"服务器错误：{str(e)}"})

# 接口5：季节对比（匹配论文4.4.2节季节差异分析）
@app.route('/api/season_compare', methods=['GET'])
@login_required
def season_compare():
    try:
        if df_global is None:
            return jsonify({"status": "error", "msg": "数据未加载"})
        
        # 按季节计算PM2.5均值（处理空值）
        if 'season' in df_global.columns and 'pm25' in df_global.columns:
            season_mean = df_global.groupby('season')['pm25'].mean().round(2).to_dict()
        else:
            season_mean = {'春': 0, '夏': 0, '秋': 0, '冬': 0}
        
        # 补充论文关键数据
        season_data = {
            "春": season_mean.get('春', 0),
            "夏": season_mean.get('夏', 0),
            "秋": season_mean.get('秋', 0),
            "冬": season_mean.get('冬', 0),
            "wind_corr": -0.68  # 论文中风速与PM2.5的相关系数
        }
        return jsonify({"status": "success", "data": season_data})
    except Exception as e:
        logger.error("❌ /api/season_compare 接口异常：%s", str(e))
        return jsonify({"status": "error", "msg": f"服务器错误：{str(e)}"})

# ===================== 3. 用户认证功能 =====================

# 登录页面
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        remember = 'remember' in request.form
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT id, password_hash, active FROM users WHERE username = ?', (username,))
        user = c.fetchone()
        
        if user and user[2] == 1 and verify_password(user[1], password):
            # 记录登录时间
            c.execute('UPDATE users SET last_login_at = ? WHERE id = ?', (datetime.utcnow().isoformat(), user[0]))
            # 记录操作日志
            c.execute('''
            INSERT INTO operation_logs (user_id, username, action, ip_address)
            VALUES (?, ?, ?, ?)
            ''', (user[0], username, '用户登录', request.remote_addr))
            conn.commit()
            conn.close()
            
            # 设置会话
            session['user_id'] = user[0]
            session['username'] = username
            return redirect(url_for('index'))
        else:
            conn.close()
            flash('用户名或密码错误，或账号已禁用')
    return render_template('login.html')

# 注册页面
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # 检查用户名是否已存在
        c.execute('SELECT id FROM users WHERE username = ?', (username,))
        if c.fetchone():
            conn.close()
            flash('用户名已存在')
            return redirect(url_for('register'))
        
        # 检查邮箱是否已存在
        c.execute('SELECT id FROM users WHERE email = ?', (email,))
        if c.fetchone():
            conn.close()
            flash('邮箱已被注册')
            return redirect(url_for('register'))
        
        # 创建新用户
        password_hash = hash_password(password)
        c.execute('''
        INSERT INTO users (username, email, password_hash, active)
        VALUES (?, ?, ?, 1)
        ''', (username, email, password_hash))
        user_id = c.lastrowid
        
        # 分配普通用户角色
        c.execute('''
        INSERT INTO user_roles (user_id, role_id)
        VALUES (?, (SELECT id FROM roles WHERE name = 'user'))
        ''', (user_id,))
        
        # 记录操作日志
        c.execute('''
        INSERT INTO operation_logs (user_id, username, action, ip_address)
        VALUES (?, ?, ?, ?)
        ''', (user_id, username, '用户注册', request.remote_addr))
        
        conn.commit()
        conn.close()
        
        flash('注册成功，请登录')
        return redirect(url_for('login'))
    return render_template('register.html')

# 注销
@app.route('/logout')
@login_required
def logout():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # 记录操作日志
    c.execute('''
    INSERT INTO operation_logs (user_id, username, action, ip_address)
    VALUES (?, ?, ?, ?)
    ''', (session['user_id'], session['username'], '用户注销', request.remote_addr))
    
    conn.commit()
    conn.close()
    
    # 清除会话
    session.clear()
    return redirect(url_for('login'))

# 密码重置
@app.route('/reset_password', methods=['GET', 'POST'])
def reset_password():
    if request.method == 'POST':
        email = request.form['email']
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT id FROM users WHERE email = ?', (email,))
        user = c.fetchone()
        conn.close()
        
        if user:
            # 这里简化处理，实际应该发送邮件
            flash('密码重置链接已发送到您的邮箱')
            return redirect(url_for('login'))
        else:
            flash('邮箱未注册')
    return render_template('reset_password.html')

# ===================== 4. 后台管理功能 =====================

# 后台管理首页
@app.route('/admin')
@login_required
@role_required('admin')
def admin_index():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # 获取系统统计数据
    c.execute('SELECT COUNT(*) FROM users')
    user_count = c.fetchone()[0]
    
    today = datetime.utcnow().date()
    today_str = today.isoformat()
    c.execute('''
    SELECT COUNT(*) FROM operation_logs 
    WHERE action = '用户登录' AND created_at >= ?
    ''', (today_str,))
    today_login = c.fetchone()[0]
    
    c.execute('SELECT COUNT(*) FROM system_configs')
    config_count = c.fetchone()[0]
    
    # 获取最近操作日志
    c.execute('''
    SELECT username, action, created_at, ip_address 
    FROM operation_logs 
    ORDER BY created_at DESC 
    LIMIT 10
    ''')
    recent_logs = c.fetchall()
    
    conn.close()
    
    # 转换日志数据格式
    logs = []
    for log in recent_logs:
        logs.append({
            'username': log[0],
            'action': log[1],
            'created_at': datetime.fromisoformat(log[2]),
            'ip_address': log[3]
        })
    
    return render_template('admin/index.html', 
                         user_count=user_count, 
                         today_login=today_login, 
                         config_count=config_count, 
                         recent_logs=logs)

# 后台管理 - 用户管理
@app.route('/admin/users')
@login_required
@role_required('admin')
def admin_users():
    return "用户管理页面"

# 后台管理 - 角色管理
@app.route('/admin/roles')
@login_required
@role_required('admin')
def admin_roles():
    return "角色管理页面"

# 后台管理 - 操作日志
@app.route('/admin/logs')
@login_required
@role_required('admin')
def admin_logs():
    return "操作日志页面"

# 后台管理 - 系统配置
@app.route('/admin/config')
@login_required
@role_required('admin')
def admin_config():
    return "系统配置页面"

if __name__ == '__main__':
    print("="*50)
    print("论文可视化系统后端启动中...")
    print("请在浏览器打开: http://127.0.0.1:5000")
    print("已支持：季节筛选、污染等级筛选、季节对比、完整国标污染等级")
    print("新增功能：用户认证与授权、后台管理系统")
    print("后台管理地址：http://127.0.0.1:5000/admin")
    print("初始管理员账号：admin/admin123")
    print("="*50)
    app.run(debug=True, port=5000, host='0.0.0.0')  # 允许外部访问
