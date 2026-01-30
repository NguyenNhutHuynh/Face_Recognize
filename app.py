import os
import cv2
import numpy as np
from deepface import DeepFace
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import json
import sqlite3
from datetime import datetime, timedelta
from functools import wraps

app = Flask(__name__)
app.secret_key = 'supersecretkey'  # Khóa bí mật cho session

# --- Database helper ---
def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

def create_tables():
    conn = get_db_connection()
    cur = conn.cursor()
    # Bảng độc giả
    cur.execute('''
        CREATE TABLE IF NOT EXISTS readers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT,
            email TEXT,
            address TEXT,
            face_embedding TEXT NOT NULL
        )
    ''')
    # Bảng lịch sử điểm danh
    cur.execute('''
        CREATE TABLE IF NOT EXISTS attendance_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reader_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            action TEXT NOT NULL,
            FOREIGN KEY(reader_id) REFERENCES readers(id)
        )
    ''')
    # Bảng sách
    cur.execute('''
        CREATE TABLE IF NOT EXISTS books (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            publish_date TEXT NOT NULL
        )
    ''')
    # Bảng mượn trả, thêm cột returned để đánh dấu trả sách
    cur.execute('''
        CREATE TABLE IF NOT EXISTS borrow_return (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reader_id INTEGER NOT NULL,
            book_id INTEGER NOT NULL,
            borrow_date TEXT NOT NULL,
            return_date TEXT NOT NULL,
            returned INTEGER DEFAULT 0,
            FOREIGN KEY(reader_id) REFERENCES readers(id),
            FOREIGN KEY(book_id) REFERENCES books(id)
        )
    ''')
    conn.commit()
    conn.close()

def add_columns():
    # Thêm cột nếu chưa tồn tại, chạy 1 lần là đủ (đảm bảo tương thích)
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("ALTER TABLE readers ADD COLUMN phone TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        cur.execute("ALTER TABLE readers ADD COLUMN email TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        cur.execute("ALTER TABLE readers ADD COLUMN address TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        cur.execute("ALTER TABLE borrow_return ADD COLUMN returned INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()

create_tables()
add_columns()

# --- Admin login required decorator ---
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'admin_logged_in' not in session:
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated_function

# --- Face embedding extraction ---
def extract_embedding_from_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    cascade_path = os.path.join('models', 'haarcascade_frontalface_default.xml')
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise IOError(f"Không thể load cascade file từ {cascade_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        raise ValueError("Không phát hiện khuôn mặt trong ảnh. Vui lòng chụp lại ảnh rõ mặt.")

    x, y, w, h = faces[0]
    face_img = img[y:y+h, x:x+w]
    face_img = cv2.resize(face_img, (160, 160))

    obj = DeepFace.represent(face_img, model_name='Facenet', enforce_detection=False)
    embedding = obj[0]['embedding']

    embedding = np.array(embedding)
    embedding_norm = embedding / np.linalg.norm(embedding)

    return embedding_norm.tolist()

def find_reader_by_embedding(embedding, threshold=0.5):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, name, face_embedding FROM readers")
    rows = cur.fetchall()
    conn.close()

    target = np.array(embedding)

    for row in rows:
        stored_embedding = np.array(json.loads(row['face_embedding']))
        dist = np.linalg.norm(stored_embedding - target)
        if dist < threshold:
            return row['id'], row['name']
    return None, None

def get_last_action(reader_id):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT action FROM attendance_log WHERE reader_id = ? ORDER BY timestamp DESC LIMIT 1", (reader_id,))
    last = cur.fetchone()
    conn.close()
    return last['action'] if last else None

def log_attendance(reader_id):
    last_action = get_last_action(reader_id)
    # Nếu lần trước là 'vao' thì lần này 'ra', ngược lại hoặc lần đầu là 'vao'
    new_action = 'ra' if last_action == 'vao' else 'vao'

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO attendance_log (reader_id, timestamp, action) VALUES (?, ?, ?)",
                (reader_id, datetime.now().isoformat(), new_action))
    conn.commit()
    conn.close()
    return new_action

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET'])
def register():
    return render_template('register.html')

@app.route('/register_face', methods=['POST'])
def register_face():
    name = request.form.get('name')
    phone = request.form.get('phone')
    email = request.form.get('email')
    address = request.form.get('address')
    image_file = request.files.get('face_image')

    if not name or not image_file:
        return jsonify({'status': 'error', 'message': 'Thiếu tên hoặc ảnh'})

    image_bytes = image_file.read()

    try:
        embedding = extract_embedding_from_image(image_bytes)
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Không nhận diện được khuôn mặt: {str(e)}'})
    
    # Kiểm tra xem khuôn mặt đã được đăng ký chưa
    existing_id, existing_name = find_reader_by_embedding(embedding)
    if existing_id:
        return jsonify({
            'status': 'error', 
            'message': f'Khuôn mặt này đã được đăng ký bởi "{existing_name}".'
        })

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO readers (name, phone, email, address, face_embedding) VALUES (?, ?, ?, ?, ?)",
                (name, phone, email, address, json.dumps(embedding)))
    conn.commit()

    
    conn.close()

    return jsonify({'status': 'success', 'message': 'Đăng ký thành công!'})
@app.route('/attendance')
def attendance():
    return render_template('attendance.html')

@app.route('/recognize_face', methods=['POST'])
def recognize_face():
    image_file = request.files.get('face_image')

    if not image_file:
        return jsonify({'status': 'error', 'message': 'Không có ảnh gửi lên'})

    image_bytes = image_file.read()

    try:
        embedding = extract_embedding_from_image(image_bytes)
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Không nhận diện được khuôn mặt: {str(e)}'})

    reader_id, name = find_reader_by_embedding(embedding)

    if reader_id:
        action = log_attendance(reader_id)
        action_vn = 'vào' if action == 'vao' else 'ra'
        return jsonify({'status': 'success', 'message': f'Xin chào {name} !'})
    else:
        return jsonify({'status': 'error', 'message': 'Không nhận diện được độc giả'})

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username == 'admin' and password == '123456':
            session['admin_logged_in'] = True
            return redirect(url_for('admin_dashboard'))
        else:
            error = 'Sai tên đăng nhập hoặc mật khẩu'
    return render_template('admin_login.html', error=error)

@app.route('/admin/logout', methods=['POST'])
@login_required
def admin_logout():
    session.pop('admin_logged_in', None)
    return redirect(url_for('admin_login'))

@app.route('/admin')
@login_required
def admin_dashboard():
    conn = get_db_connection()
    readers = conn.execute('SELECT id, name, phone, email, address FROM readers').fetchall()
    conn.close()
    return render_template('admin_dashboard.html', readers=readers)

@app.route('/admin/readers/edit', methods=['POST'])
@login_required
def admin_edit_reader():
    reader_id = request.form.get('id')
    new_name = request.form.get('name')
    new_phone = request.form.get('phone')
    new_email = request.form.get('email')
    new_address = request.form.get('address')
    if not reader_id or not new_name:
        return jsonify({'status': 'error', 'message': 'Thiếu dữ liệu'})
    conn = get_db_connection()
    conn.execute('''
        UPDATE readers
        SET name = ?, phone = ?, email = ?, address = ?
        WHERE id = ?
    ''', (new_name, new_phone, new_email, new_address, reader_id))
    conn.commit()
    conn.close()
    return jsonify({'status': 'success', 'message': 'Cập nhật thông tin thành công'})

@app.route('/admin/readers/delete', methods=['POST'])
@login_required
def admin_delete_reader():
    reader_id = request.form.get('id')
    if not reader_id:
        return jsonify({'status': 'error', 'message': 'Thiếu ID độc giả'})
    conn = get_db_connection()
    conn.execute('DELETE FROM readers WHERE id = ?', (reader_id,))
    conn.execute('DELETE FROM attendance_log WHERE reader_id = ?', (reader_id,))
    conn.commit()
    conn.close()
    return jsonify({'status': 'success', 'message': 'Xóa độc giả thành công'})

@app.route('/admin/logs/<int:reader_id>')
@login_required
def admin_logs(reader_id):
    conn = get_db_connection()
    reader = conn.execute('SELECT id, name FROM readers WHERE id = ?', (reader_id,)).fetchone()
    logs = conn.execute('SELECT timestamp, action FROM attendance_log WHERE reader_id = ? ORDER BY timestamp DESC', (reader_id,)).fetchall()
    conn.close()
    if reader is None:
        return "Độc giả không tồn tại", 404
    return render_template('admin_logs.html', reader=reader, logs=logs)

# --- Quản lý sách ---
@app.route('/admin/books')
@login_required
def admin_books():
    conn = get_db_connection()
    books = conn.execute('SELECT id, title, author, publish_date FROM books').fetchall()
    conn.close()
    return render_template('admin_books.html', books=books)

@app.route('/admin/books/add', methods=['POST'])
@login_required
def admin_add_book():
    title = request.form.get('title')
    author = request.form.get('author')
    publish_date = request.form.get('publish_date')

    if not title or not author or not publish_date:
        return jsonify({'status': 'error', 'message': 'Vui lòng nhập đầy đủ thông tin sách.'})

    conn = get_db_connection()
    conn.execute('INSERT INTO books (title, author, publish_date) VALUES (?, ?, ?)', (title, author, publish_date))
    conn.commit()
    conn.close()

    return jsonify({'status': 'success', 'message': 'Thêm sách thành công!'})

@app.route('/admin/books/delete', methods=['POST'])
@login_required
def admin_delete_book():
    book_id = request.form.get('id')
    if not book_id:
        return jsonify({'status': 'error', 'message': 'Thiếu ID sách'})

    conn = get_db_connection()
    conn.execute('DELETE FROM books WHERE id = ?', (book_id,))
    conn.commit()
    conn.close()

    return jsonify({'status': 'success', 'message': 'Xóa sách thành công!'})

# --- Quản lý mượn trả ---
@app.route('/admin/borrow_return')
@login_required
def admin_borrow_return():
    conn = get_db_connection()
    # Đọc danh sách độc giả và sách để chọn
    readers = conn.execute('SELECT id, name FROM readers ORDER BY name').fetchall()
    books = conn.execute('SELECT id, title FROM books ORDER BY title').fetchall()

    # Đọc danh sách mượn trả, join với tên độc giả và tên sách
    borrowings = conn.execute('''
        SELECT br.id, r.name AS reader_name, b.title AS book_title, br.borrow_date, br.return_date, br.returned
        FROM borrow_return br
        JOIN readers r ON br.reader_id = r.id
        JOIN books b ON br.book_id = b.id
        ORDER BY br.id DESC
    ''').fetchall()
    conn.close()
    return render_template('admin_borrow_return.html', readers=readers, books=books, borrowings=borrowings)

@app.route('/admin/borrow_return/add', methods=['POST'])
@login_required
def admin_add_borrow_return():
    reader_id = request.form.get('reader_id')
    book_id = request.form.get('book_id')
    borrow_date = request.form.get('borrow_date')

    if not reader_id or not book_id or not borrow_date:
        return jsonify({'status': 'error', 'message': 'Vui lòng nhập đầy đủ thông tin mượn trả.'})

    try:
        borrow_date_obj = datetime.strptime(borrow_date, "%Y-%m-%d")
    except ValueError:
        return jsonify({'status': 'error', 'message': 'Ngày mượn không hợp lệ.'})

    # Ngày trả là 15 ngày sau ngày mượn
    return_date_obj = borrow_date_obj + timedelta(days=15)
    return_date = return_date_obj.strftime("%Y-%m-%d")

    conn = get_db_connection()
    conn.execute('''
        INSERT INTO borrow_return (reader_id, book_id, borrow_date, return_date, returned)
        VALUES (?, ?, ?, ?, 0)
    ''', (reader_id, book_id, borrow_date, return_date))
    conn.commit()
    conn.close()

    return jsonify({'status': 'success', 'message': 'Thêm thông tin mượn trả thành công!'})

@app.route('/admin/borrow_return/return', methods=['POST'])
@login_required
def return_book():
    borrow_id = request.form.get('borrow_id')
    if not borrow_id:
        return jsonify({'status': 'error', 'message': 'Thiếu ID mượn trả.'})
    conn = get_db_connection()
    conn.execute('UPDATE borrow_return SET returned = 1 WHERE id = ?', (borrow_id,))
    conn.commit()
    conn.close()
    return jsonify({'status': 'success', 'message': 'Trả sách thành công!'})

# --- Báo cáo thống kê ---
@app.route('/admin/report')
@login_required
def admin_report():
    conn = get_db_connection()
    # Lấy thông tin tổng hợp mượn trả
    report_data = conn.execute('''
        SELECT
            r.id as reader_id,
            r.name AS reader_name,
            COUNT(br.id) AS total_borrowed,
            SUM(CASE WHEN br.returned = 1 THEN 1 ELSE 0 END) AS total_returned,
            SUM(CASE WHEN br.returned = 0 THEN 1 ELSE 0 END) AS currently_borrowed
        FROM readers r
        LEFT JOIN borrow_return br ON r.id = br.reader_id
        GROUP BY r.id
        ORDER BY r.name
    ''').fetchall()

    # Lấy tên sách mà từng độc giả đã mượn (danh sách sách, chưa phân biệt trả hay chưa)
    books_per_reader = {}
    rows = conn.execute('''
        SELECT r.id as reader_id, b.title
        FROM readers r
        LEFT JOIN borrow_return br ON r.id = br.reader_id
        LEFT JOIN books b ON br.book_id = b.id
        WHERE b.title IS NOT NULL
        ORDER BY r.name
    ''').fetchall()

    for row in rows:
        rid = row['reader_id']
        title = row['title']
        if rid not in books_per_reader:
            books_per_reader[rid] = []
        if title not in books_per_reader[rid]:
            books_per_reader[rid].append(title)

    # Gán thêm trường book_titles vào mỗi report
    results = []
    for row in report_data:
        report_dict = dict(row)
        report_dict['book_titles'] = books_per_reader.get(row['reader_id'], [])
        results.append(report_dict)

    conn.close()
    return render_template('admin_report.html', reports=results)


if __name__ == '__main__':
    app.run(debug=True)
