
from __future__ import annotations #dùng trên mac câp python 3.7 trở lên
import mysql.connector
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, session, send_from_directory, abort
from flask_babel import Babel, gettext as _
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from werkzeug.security import generate_password_hash, check_password_hash
import json
import os
import pandas as pd
import io
import time
import urllib.parse
from werkzeug.utils import secure_filename
import re #dùng cho macbook nhí note
import csv
import secrets

from predictor import XGBoostGraduationFramework

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', 'uploads')

# Security: MUST be set via environment variables in production.
app.config['JWT_SECRET_KEY'] = os.getenv('JWT_SECRET_KEY', 'dev-insecure-change-me')
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'dev-insecure-change-me')

# Cookie hardening (safe defaults; only fully effective under HTTPS).
app.config.setdefault('SESSION_COOKIE_HTTPONLY', True)
app.config.setdefault('SESSION_COOKIE_SAMESITE', 'Lax')
_FLASK_ENV = (os.getenv('FLASK_ENV') or '').strip().lower()
if _FLASK_ENV == 'production':
    app.config['SESSION_COOKIE_SECURE'] = True

    # Fail fast in production if secrets were not provided.
    if app.config.get('JWT_SECRET_KEY') in (None, '', 'dev-insecure-change-me'):
        raise RuntimeError('JWT_SECRET_KEY must be set in production')
    if app.secret_key in (None, '', 'dev-insecure-change-me'):
        raise RuntimeError('FLASK_SECRET_KEY must be set in production')

# --- i18n (Vietnamese / English) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUPPORTED_LANGUAGES = ['vi', 'en']
app.config['BABEL_DEFAULT_LOCALE'] = 'vi'
app.config['BABEL_TRANSLATION_DIRECTORIES'] = os.path.join(BASE_DIR, 'translations')

babel = Babel()


def select_locale() -> str:
    lang = (session.get('lang') or '').strip().lower()
    if lang in SUPPORTED_LANGUAGES:
        return lang

    best = request.accept_languages.best_match(SUPPORTED_LANGUAGES)
    return best or app.config.get('BABEL_DEFAULT_LOCALE', 'vi')


# Flask-Babel v4 expects selectors to be passed into init_app.
babel.init_app(app, locale_selector=select_locale)


@app.before_request
def _capture_language_choice() -> None:
    """Persist language choice via query param: ?lang=vi|en"""
    lang = (request.args.get('lang') or '').strip().lower()
    if lang in SUPPORTED_LANGUAGES:
        session['lang'] = lang


def _url_for_lang(lang: str) -> str:
    """Build current-page URL with language parameter preserved."""
    lang = (lang or '').strip().lower()
    if lang not in SUPPORTED_LANGUAGES:
        lang = app.config.get('BABEL_DEFAULT_LOCALE', 'vi')

    try:
        endpoint = request.endpoint
        if not endpoint:
            raise RuntimeError('no endpoint')

        view_args = dict(request.view_args or {})
        query_args = dict(request.args.to_dict(flat=True) or {})
        query_args['lang'] = lang
        return url_for(endpoint, **view_args, **query_args)
    except Exception:
        # Fallback: keep path and rebuild query string
        try:
            args = dict(request.args.to_dict(flat=True) or {})
            args['lang'] = lang
            qs = urllib.parse.urlencode(args)
            return (request.path or '/') + ('?' + qs if qs else '')
        except Exception:
            return '/'


@app.context_processor
def inject_i18n_context():
    return {
        'current_lang': select_locale(),
        'supported_langs': SUPPORTED_LANGUAGES,
        'url_for_lang': _url_for_lang,
    }


def _batch_results_dir() -> str:
    """Directory for persisting batch prediction results."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    folder = app.config.get('UPLOAD_FOLDER', 'uploads')
    return os.path.join(base_dir, folder, 'batch_results')


def _ensure_batch_results_dir() -> str:
    d = _batch_results_dir()
    os.makedirs(d, exist_ok=True)
    return d


def _new_batch_id() -> str:
    # Timestamp + random for stable uniqueness.
    return f"{int(time.time() * 1000)}_{secrets.token_hex(4)}"


def _batch_json_path(batch_id: str) -> str:
    return os.path.join(_ensure_batch_results_dir(), f"{secure_filename(str(batch_id))}.json")


def _save_batch_payload(batch_id: str, payload: dict) -> None:
    path = _batch_json_path(batch_id)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False)


def _load_batch_payload(batch_id: str) -> dict | None:
    path = _batch_json_path(batch_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _risk_level_from_pct(risk_pct: float) -> str:
    try:
        v = float(risk_pct)
    except Exception:
        v = 0.0
    if v >= 70.0:
        return 'Cao'
    if v >= 40.0:
        return 'Trung bình'
    return 'Thấp'


def _reason_breakdown_from_probs(probs: dict) -> dict:
    """Map raw probability labels to 3 high-level 'reasons' used by dashboard UI."""
    out = {
        'Thiếu môn bắt buộc': 0.0,
        'Chưa đạt TOEIC': 0.0,
        'GPA thấp': 0.0,
    }
    if not isinstance(probs, dict):
        return out

    for label, prob in probs.items():
        try:
            p = float(prob)
        except Exception:
            continue
        if p <= 0:
            continue
        s = str(label).lower()
        if 'toeic' in s:
            out['Chưa đạt TOEIC'] += p
            continue
        if 'môn học' in s or 'mon hoc' in s:
            out['Thiếu môn bắt buộc'] += p
            continue
        if 'đình chỉ' in s or 'dinh chi' in s:
            out['GPA thấp'] += p
            continue
        # Fallback: group other negative outcomes into "Thiếu môn".
        if _is_delay_risk_label(s):
            out['Thiếu môn bắt buộc'] += p

    # Normalize to percentage (sum may be <1 depending on label space)
    for k in list(out.keys()):
        try:
            out[k] = round(float(out[k]) * 100.0, 1)
        except Exception:
            out[k] = 0.0
    return out


def _normalize_student_info_for_batch(raw: dict | None, fallback_mssv: str | None = None) -> dict:
    raw = raw or {}
    normalized = dict(raw)
    name_from_parts = ((raw.get('ho_dem') or '') + ' ' + (raw.get('ten') or '')).strip()
    normalized['name'] = normalized.get('name') or raw.get('full_name') or name_from_parts or ''
    normalized['student_id'] = normalized.get('student_id') or raw.get('mssv') or (fallback_mssv or '')
    return normalized


@app.route('/api/student_dashboard')
@jwt_required(optional=True)
def api_student_dashboard():
    """Dashboard data for current logged-in student.

    Returns:
    - notice: delta message based on latest 2 predictions
    - trend: ascending time series for chart
    - history: recent rows (desc) for table/list
    """
    mssv = session.get('mssv')
    if not mssv:
        try:
            mssv = get_jwt_identity()
        except Exception:
            mssv = None
    if not mssv:
        return jsonify({'ok': False, 'error': 'unauthorized'}), 401

    # How many points to show on chart/table.
    trend_limit = 12
    recent_limit = 10  # used for right-side summary and "latest"

    # Pagination for main history table (requested: 5 rows per page).
    try:
        page_size = int(request.args.get('page_size', '5'))
    except Exception:
        page_size = 5
    if page_size < 1:
        page_size = 5
    if page_size > 50:
        page_size = 50

    page_arg = (request.args.get('page') or '').strip()
    try:
        page = int(page_arg) if page_arg else None
    except Exception:
        page = None

    history_id_arg = (request.args.get('history_id') or '').strip()
    try:
        history_id = int(history_id_arg) if history_id_arg else None
    except Exception:
        history_id = None
    if page is not None and page < 1:
        page = 1

    conn = _get_mysql_connection()
    try:
        cur = conn.cursor()

        # Get recent records for trend (descending, then reverse for chart).
        cur.execute(
            'SELECT id, prediction_result, analysis_summary, timestamp '
            'FROM prediction_history WHERE mssv = %s ORDER BY id DESC LIMIT %s',
            (str(mssv), int(trend_limit)),
        )
        trend_rows_desc = cur.fetchall() or []

        # Total count for pagination.
        cur.execute('SELECT COUNT(*) FROM prediction_history WHERE mssv = %s', (str(mssv),))
        total_count = int((cur.fetchone() or [0])[0] or 0)

        # If caller gives history_id but no explicit page, compute the page containing that row.
        if history_id is not None and page is None:
            try:
                cur.execute(
                    'SELECT COUNT(*) FROM prediction_history WHERE mssv = %s AND id > %s',
                    (str(mssv), int(history_id)),
                )
                newer_count = int((cur.fetchone() or [0])[0] or 0)
                page = int(newer_count // page_size) + 1
            except Exception:
                page = 1

        if page is None:
            page = 1

        total_pages = int((total_count + page_size - 1) // page_size) if total_count > 0 else 1
        if page > total_pages:
            page = total_pages
        if page < 1:
            page = 1

        offset = int((page - 1) * page_size)

        # Page rows for main table. To compute delta consistently across pages,
        # fetch one extra row that is immediately newer than the first row in this page.
        if offset > 0:
            cur.execute(
                'SELECT id, prediction_result, analysis_summary, timestamp '
                'FROM prediction_history WHERE mssv = %s ORDER BY id DESC LIMIT %s OFFSET %s',
                (str(mssv), int(page_size + 1), int(offset - 1)),
            )
            table_rows_desc = cur.fetchall() or []
        else:
            cur.execute(
                'SELECT id, prediction_result, analysis_summary, timestamp '
                'FROM prediction_history WHERE mssv = %s ORDER BY id DESC LIMIT %s OFFSET %s',
                (str(mssv), int(page_size), int(offset)),
            )
            table_rows_desc = cur.fetchall() or []

        # Recent rows for right-side summary (always the newest).
        cur.execute(
            'SELECT id, prediction_result, analysis_summary, timestamp '
            'FROM prediction_history WHERE mssv = %s ORDER BY id DESC LIMIT %s',
            (str(mssv), int(recent_limit)),
        )
        recent_rows_desc = cur.fetchall() or []
    finally:
        try:
            conn.close()
        except Exception:
            pass

    def _parse_probs(raw):
        try:
            return json.loads(raw) if isinstance(raw, str) else (raw or {})
        except Exception:
            return {}

    def _top_label_and_prob(probabilities: dict) -> tuple[str | None, float | None]:
        if not isinstance(probabilities, dict) or not probabilities:
            return None, None
        best_label = None
        best_prob = None
        for label, prob in probabilities.items():
            try:
                p = float(prob)
            except Exception:
                continue
            if best_prob is None or p > best_prob:
                best_prob = p
                try:
                    best_label = str(label)
                except Exception:
                    best_label = None
        if best_prob is None:
            return None, None
        if best_prob < 0.0:
            best_prob = 0.0
        # Do not clamp upper bound; keep raw model output.
        return best_label, float(best_prob)

    def _format_date(ts) -> str:
        try:
            # MySQL connector may return datetime
            return ts.strftime('%d/%m/%Y')
        except Exception:
            return str(ts or '')

    def _status_from_risk_pct(risk_pct: float) -> str:
        try:
            v = float(risk_pct)
        except Exception:
            v = 0.0
        if v >= 70.0:
            return 'Cao'
        if v >= 40.0:
            return 'Trung bình'
        return 'Thấp'

    # Build trend (ascending)
    trend = []
    for row in reversed(trend_rows_desc):
        _id, pred_raw, analysis_summary, ts = row
        probs = _parse_probs(pred_raw)
        risk_pct = round(_compute_delay_risk(probs) * 100.0, 1) if isinstance(probs, dict) else 0.0
        top_label, top_prob = _top_label_and_prob(probs)
        trend.append(
            {
                'id': int(_id),
                'date': _format_date(ts),
                'timestamp': _format_date(ts),
                'risk_pct': float(risk_pct),
                'status': _status_from_risk_pct(risk_pct),
                'analysis_summary': (analysis_summary or ''),
                'top_label': top_label,
                'top_prob': top_prob,
            }
        )

    # Build table rows (descending) + delta vs immediately newer prediction.
    history = []
    prev_risk = None

    rows_for_delta = list(table_rows_desc)
    if offset > 0 and rows_for_delta:
        # Seed prev_risk from the extra (newer) row; then skip it in output.
        try:
            _seed_id, _seed_pred_raw, _seed_summary, _seed_ts = rows_for_delta[0]
            _seed_probs = _parse_probs(_seed_pred_raw)
            prev_risk = round(_compute_delay_risk(_seed_probs) * 100.0, 1) if isinstance(_seed_probs, dict) else 0.0
        except Exception:
            prev_risk = None
        rows_for_delta = rows_for_delta[1:]

    for row in rows_for_delta:
        _id, pred_raw, analysis_summary, ts = row
        probs = _parse_probs(pred_raw)
        risk_pct = round(_compute_delay_risk(probs) * 100.0, 1) if isinstance(probs, dict) else 0.0
        top_label, top_prob = _top_label_and_prob(probs)
        delta = None
        if prev_risk is not None:
            try:
                delta = round(float(risk_pct) - float(prev_risk), 1)
            except Exception:
                delta = None
        prev_risk = risk_pct
        history.append(
            {
                'id': int(_id),
                'date': _format_date(ts),
                'risk_pct': float(risk_pct),
                'delta_pct': delta,
                'status': _status_from_risk_pct(risk_pct),
                'analysis_summary': (analysis_summary or ''),
                'top_label': top_label,
                'top_prob': top_prob,
            }
        )

    # Build recent list for the right-side summary (descending)
    recent = []
    for row in recent_rows_desc:
        _id, pred_raw, analysis_summary, ts = row
        probs = _parse_probs(pred_raw)
        risk_pct = round(_compute_delay_risk(probs) * 100.0, 1) if isinstance(probs, dict) else 0.0
        top_label, top_prob = _top_label_and_prob(probs)
        recent.append(
            {
                'id': int(_id),
                'date': _format_date(ts),
                'risk_pct': float(risk_pct),
                'status': _status_from_risk_pct(risk_pct),
                'analysis_summary': (analysis_summary or ''),
                'top_label': top_label,
                'top_prob': top_prob,
            }
        )

    notice = None
    try:
        notice = _get_latest_prediction_notice_for_student(str(mssv))
    except Exception:
        notice = None

    latest = recent[0] if recent else None
    pagination = {
        'page': int(page),
        'page_size': int(page_size),
        'total': int(total_count),
        'total_pages': int(total_pages),
    }
    return jsonify(
        {
            'ok': True,
            'mssv': str(mssv),
            'notice': notice,
            'latest': latest,
            'trend': trend,
            'history': history,
            'recent': recent,
            'pagination': pagination,
        }
    )


_AVATAR_ALLOWED_EXTS = {'.png', '.jpg', '.jpeg', '.webp'}


def _avatar_dir() -> str:
    return os.path.join(app.config.get('UPLOAD_FOLDER', 'uploads'), 'avatars')


def _safe_avatar_basename(username: str) -> str:
    # secure_filename strips path chars; also avoid empty.
    v = secure_filename((username or '').strip())
    return v or 'user'


def _find_existing_avatar_path(username: str) -> str | None:
    base = _safe_avatar_basename(username)
    avatar_dir = _avatar_dir()
    for ext in _AVATAR_ALLOWED_EXTS:
        p = os.path.join(avatar_dir, base + ext)
        if os.path.exists(p) and os.path.isfile(p):
            return p
    return None

# MySQL (XAMPP) config: ưu tiên DB theo env var, fallback sang các tên thường gặp
MYSQL_HOST = os.getenv('MYSQL_HOST', 'localhost')
MYSQL_USER = os.getenv('MYSQL_USER', 'root')
MYSQL_PASSWORD = os.getenv('MYSQL_PASSWORD', '')
MYSQL_DATABASE_CANDIDATES = [
    os.getenv('MYSQL_DATABASE'),
    'SinhVien',
    'sinhvien',
]


def _get_mysql_connection():
    """Kết nối MySQL; thử lần lượt các database name phổ biến."""
    last_exc = None
    for db_name in MYSQL_DATABASE_CANDIDATES:
        if not db_name:
            continue
        try:
            return mysql.connector.connect(
                host=MYSQL_HOST,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                database=db_name,
            )
        except Exception as e:
            last_exc = e
            continue
    if last_exc:
        raise last_exc
    raise RuntimeError('Missing MYSQL_DATABASE and no default candidates available')


def _verify_password(stored_password, provided_password):
    """Hỗ trợ cả mật khẩu plaintext và hash Werkzeug."""
    if stored_password is None or provided_password is None:
        return False
    try:
        if str(stored_password) == str(provided_password):
            return True
    except Exception:
        pass
    try:
        return check_password_hash(stored_password, provided_password)
    except Exception:
        return False


def _mysql_get_user_by_username(username):
    """Lấy user từ bảng `users` (MySQL). Trả dict: {username,password,role,...} hoặc None."""
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT id, username, password, role FROM users WHERE username = %s', (username,))
        row = cursor.fetchone()
        return row
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_upsert_user(username, password, role='student'):
    """Tạo user nếu chưa có; nếu có rồi thì không ghi đè mật khẩu."""
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        # Nếu bảng users có UNIQUE(username) thì INSERT IGNORE sẽ hoạt động.
        # Nếu không, vẫn an toàn vì chỉ dùng cho demo/seed.
        cursor.execute(
            'INSERT IGNORE INTO users (username, password, role) VALUES (%s, %s, %s)',
            (username, generate_password_hash(password), role),
        )
        conn.commit()
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_update_password(username, new_password):
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('UPDATE users SET password = %s WHERE username = %s', (generate_password_hash(new_password), username))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _validate_password_policy(password: str) -> str | None:
    """Return error message if password does not meet policy, else None.

    Policy:
    - >= 8 chars
    - at least 1 lowercase
    - at least 1 uppercase
    - at least 1 digit
    - at least 1 special character
    """
    import re
    pw = password or ''
    if len(pw) < 8:
        return _('Mật khẩu mới phải có độ dài tối thiểu 8 ký tự.')
    if not re.search(r'[a-z]', pw):
        return _('Mật khẩu mới phải có ít nhất 1 chữ thường.')
    if not re.search(r'[A-Z]', pw):
        return _('Mật khẩu mới phải có ít nhất 1 chữ hoa.')
    if not re.search(r'\d', pw):
        return _('Mật khẩu mới phải có ít nhất 1 chữ số.')
    if not re.search(r'[^A-Za-z0-9]', pw):
        return _('Mật khẩu mới phải có ít nhất 1 ký tự đặc biệt.')
    return None


def _mysql_count_users(*, role: str | None = None, username_query: str | None = None):
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        role_val = (role or '').strip()
        q_val = (username_query or '').strip()

        where = []
        params = []
        if role_val:
            where.append('LOWER(role) = LOWER(%s)')
            params.append(role_val)
        if q_val:
            where.append('LOWER(username) LIKE LOWER(%s)')
            params.append(f"%{q_val}%")

        if where:
            cursor.execute(f"SELECT COUNT(*) FROM users WHERE {' AND '.join(where)}", tuple(params))
        else:
            cursor.execute('SELECT COUNT(*) FROM users')
        return int((cursor.fetchone() or [0])[0])
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_list_users(*, limit: int = 10, offset: int = 0, role: str | None = None, username_query: str | None = None):
    """Danh sách users để admin quản lý (phân trang)."""
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        role_val = (role or '').strip()
        q_val = (username_query or '').strip()

        where = []
        params = []
        if role_val:
            where.append('LOWER(role) = LOWER(%s)')
            params.append(role_val)
        if q_val:
            where.append('LOWER(username) LIKE LOWER(%s)')
            params.append(f"%{q_val}%")

        sql = 'SELECT id, username, role FROM users'
        if where:
            sql += f" WHERE {' AND '.join(where)}"
        sql += ' ORDER BY id DESC LIMIT %s OFFSET %s'
        params.extend([int(limit), int(offset)])
        cursor.execute(sql, tuple(params))
        return cursor.fetchall() or []
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_get_user_by_id(user_id: int):
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT id, username, password, role FROM users WHERE id = %s', (int(user_id),))
        return cursor.fetchone()
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_get_student_fullname(mssv: str) -> str | None:
    """Get student's full name from `sinhvien_scores` by MSSV.

    Expected columns: Ho_dem, Ten (case-insensitive in MySQL).
    Returns None when not found or empty.
    """
    mssv_val = (mssv or '').strip()
    if not mssv_val:
        return None
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT Ho_dem, Ten FROM sinhvien_scores WHERE MSSV = %s LIMIT 1', (mssv_val,))
        row = cursor.fetchone() or {}
        ho_dem = (row.get('Ho_dem') or row.get('ho_dem') or '').strip()
        ten = (row.get('Ten') or row.get('ten') or '').strip()
        fullname = (ho_dem + ' ' + ten).strip()
        return fullname or None
    except Exception:
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_get_teacher_fullname(username: str) -> str | None:
    """Get teacher/admin fullname from `teacher_profiles` by username.

    Returns None when not found.
    """
    user_val = (username or '').strip()
    if not user_val:
        return None
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT ho_dem, ten FROM teacher_profiles WHERE username = %s LIMIT 1', (user_val,))
        row = cursor.fetchone() or {}
        ho_dem = (row.get('ho_dem') or row.get('Ho_dem') or '').strip()
        ten = (row.get('ten') or row.get('Ten') or '').strip()
        fullname = (ho_dem + ' ' + ten).strip()
        return fullname or None
    except Exception:
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_get_teacher_profile(username: str) -> dict | None:
    """Get teacher/admin profile from `teacher_profiles` by username.

    Expected columns (best-effort): ho_dem, ten, email, phone.
    Returns None when not found.
    """
    user_val = (username or '').strip()
    if not user_val:
        return None
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(
                'SELECT username, ho_dem, ten, email, phone, homeroom_classes FROM teacher_profiles WHERE username = %s LIMIT 1',
                (user_val,),
            )
        except Exception:
            # Older schema: might not have email/phone/homeroom_classes.
            try:
                cursor.execute(
                    'SELECT username, ho_dem, ten, email, phone FROM teacher_profiles WHERE username = %s LIMIT 1',
                    (user_val,),
                )
            except Exception:
                cursor.execute(
                    'SELECT username, ho_dem, ten FROM teacher_profiles WHERE username = %s LIMIT 1',
                    (user_val,),
                )
        row = cursor.fetchone() or None
        return row
    except Exception:
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_upsert_teacher_profile(
    *,
    username: str,
    ho_dem: str | None,
    ten: str | None,
    email: str | None = None,
    phone: str | None = None,
    homeroom_classes: str | None = None,
):
    """Insert/update teacher_profiles row for teacher/admin.

    Uses a SELECT then INSERT/UPDATE to avoid requiring a UNIQUE constraint.
    """
    user_val = (username or '').strip()
    if not user_val:
        raise ValueError('Thiếu username để lưu teacher_profiles')

    ho_dem_val = (ho_dem or '').strip() or None
    ten_val = (ten or '').strip() or None
    email_val = (email or '').strip() or None
    phone_val = (phone or '').strip() or None
    homeroom_val = (homeroom_classes or '').strip() or None

    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT id FROM teacher_profiles WHERE username = %s LIMIT 1', (user_val,))
        exists = cursor.fetchone() is not None

        if exists:
            try:
                cursor.execute(
                    'UPDATE teacher_profiles SET ho_dem=%s, ten=%s, email=%s, phone=%s, homeroom_classes=%s WHERE username=%s',
                    (ho_dem_val, ten_val, email_val, phone_val, homeroom_val, user_val),
                )
            except Exception:
                # Older schema without some columns.
                try:
                    cursor.execute(
                        'UPDATE teacher_profiles SET ho_dem=%s, ten=%s, email=%s, phone=%s WHERE username=%s',
                        (ho_dem_val, ten_val, email_val, phone_val, user_val),
                    )
                except Exception:
                    cursor.execute(
                        'UPDATE teacher_profiles SET ho_dem=%s, ten=%s WHERE username=%s',
                        (ho_dem_val, ten_val, user_val),
                    )
        else:
            try:
                cursor.execute(
                    'INSERT INTO teacher_profiles (username, ho_dem, ten, email, phone, homeroom_classes) VALUES (%s, %s, %s, %s, %s, %s)',
                    (user_val, ho_dem_val, ten_val, email_val, phone_val, homeroom_val),
                )
            except Exception:
                try:
                    cursor.execute(
                        'INSERT INTO teacher_profiles (username, ho_dem, ten, email, phone) VALUES (%s, %s, %s, %s, %s)',
                        (user_val, ho_dem_val, ten_val, email_val, phone_val),
                    )
                except Exception:
                    cursor.execute(
                        'INSERT INTO teacher_profiles (username, ho_dem, ten) VALUES (%s, %s, %s)',
                        (user_val, ho_dem_val, ten_val),
                    )
        conn.commit()
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_list_teachers_with_homeroom(*, username_query: str | None = None, limit: int = 500, offset: int = 0) -> list[dict]:
    """List teacher users with profile + homeroom_classes (best-effort).

    Returns a list of dicts:
      - username, role
      - fullname, email, phone
      - homeroom_classes: list[str]

    This function tolerates older DB schemas where `teacher_profiles` (or
    `homeroom_classes`) may not exist.
    """
    q_val = (username_query or '').strip()
    conn = _get_mysql_connection()
    try:
        cur = conn.cursor(dictionary=True)
        rows = []
        try:
            where = ['LOWER(u.role) = LOWER(%s)']
            params: list = ['teacher']
            if q_val:
                where.append('LOWER(u.username) LIKE LOWER(%s)')
                params.append(f"%{q_val}%")

            sql = (
                'SELECT u.username, u.role, '
                'tp.ho_dem, tp.ten, tp.email, tp.phone, tp.homeroom_classes '
                'FROM users u '
                'LEFT JOIN teacher_profiles tp ON u.username = tp.username '
                f"WHERE {' AND '.join(where)} "
                'ORDER BY u.username ASC LIMIT %s OFFSET %s'
            )
            params.extend([int(limit), int(offset)])
            cur.execute(sql, tuple(params))
            rows = cur.fetchall() or []
        except Exception:
            # Fallback when `teacher_profiles` is missing.
            where = ['LOWER(role) = LOWER(%s)']
            params2: list = ['teacher']
            if q_val:
                where.append('LOWER(username) LIKE LOWER(%s)')
                params2.append(f"%{q_val}%")
            sql2 = f"SELECT username, role FROM users WHERE {' AND '.join(where)} ORDER BY username ASC LIMIT %s OFFSET %s"
            params2.extend([int(limit), int(offset)])
            cur.execute(sql2, tuple(params2))
            rows = cur.fetchall() or []

        out: list[dict] = []
        for r in rows:
            username = (r.get('username') or '').strip()
            role = (r.get('role') or '').strip()
            ho_dem = (r.get('ho_dem') or r.get('Ho_dem') or '').strip()
            ten = (r.get('ten') or r.get('Ten') or '').strip()
            email = (r.get('email') or '').strip()
            phone = (r.get('phone') or '').strip()

            # If we fell back to users-only query, attempt to enrich via teacher profile.
            if (not ho_dem and not ten and not email and not phone and 'homeroom_classes' not in r) and username:
                prof = _mysql_get_teacher_profile(username) or {}
                ho_dem = (prof.get('ho_dem') or prof.get('Ho_dem') or '').strip()
                ten = (prof.get('ten') or prof.get('Ten') or '').strip()
                email = (prof.get('email') or '').strip()
                phone = (prof.get('phone') or '').strip()
                homeroom_raw = prof.get('homeroom_classes')
            else:
                homeroom_raw = r.get('homeroom_classes')

            fullname = (ho_dem + ' ' + ten).strip() or (_mysql_get_teacher_fullname(username) or '')
            out.append(
                {
                    'username': username,
                    'role': role,
                    'fullname': fullname,
                    'email': email,
                    'phone': phone,
                    'homeroom_classes': _parse_homeroom_classes(homeroom_raw),
                }
            )
        return out
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_delete_teacher_profile(username: str) -> bool:
    user_val = (username or '').strip()
    if not user_val:
        return False
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('DELETE FROM teacher_profiles WHERE username=%s', (user_val,))
        conn.commit()
        return cursor.rowcount > 0
    except Exception:
        return False
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_migrate_teacher_profile_username(old_username: str, new_username: str) -> None:
    old_u = (old_username or '').strip()
    new_u = (new_username or '').strip()
    if not old_u or not new_u or old_u == new_u:
        return
    prof = _mysql_get_teacher_profile(old_u)
    if not prof:
        return
    _mysql_upsert_teacher_profile(
        username=new_u,
        ho_dem=prof.get('ho_dem'),
        ten=prof.get('ten'),
        email=prof.get('email'),
        phone=prof.get('phone'),
        homeroom_classes=prof.get('homeroom_classes'),
    )
    _mysql_delete_teacher_profile(old_u)


def _mysql_user_exists(username: str):
    username = (username or '').strip()
    if not username:
        return False
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM users WHERE username = %s', (username,))
        return (cursor.fetchone() or [0])[0] > 0
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_create_user(username: str, password: str, role: str):
    """Tạo user mới (luôn hash mật khẩu)."""
    username = (username or '').strip()
    password = (password or '').strip()
    role = (role or 'student').strip() or 'student'
    if not username:
        raise ValueError('Tài khoản không được để trống')
    if not password:
        raise ValueError('Mật khẩu không được để trống')
    if _mysql_user_exists(username):
        raise ValueError('Tài khoản đã tồn tại')

    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO users (username, password, role) VALUES (%s, %s, %s)',
            (username, generate_password_hash(password), role),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_update_user(user_id: int, *, username: str, role: str, new_password: str | None = None):
    """Cập nhật user; nếu có new_password thì reset mật khẩu."""
    username = (username or '').strip()
    role = (role or '').strip()
    if not username:
        raise ValueError('Tài khoản không được để trống')
    if not role:
        raise ValueError('Role không được để trống')

    existing = _mysql_get_user_by_id(user_id)
    if not existing:
        raise ValueError('Không tìm thấy user')

    # Nếu đổi username thì phải đảm bảo không trùng.
    if str(existing.get('username') or '') != username and _mysql_user_exists(username):
        raise ValueError('Tài khoản đã tồn tại')

    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        if new_password is not None and str(new_password).strip() != '':
            cursor.execute(
                'UPDATE users SET username=%s, role=%s, password=%s WHERE id=%s',
                (username, role, generate_password_hash(new_password), int(user_id)),
            )
        else:
            cursor.execute(
                'UPDATE users SET username=%s, role=%s WHERE id=%s',
                (username, role, int(user_id)),
            )
        conn.commit()
        return existing.get('username')
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_delete_user(user_id: int):
    """Xóa user theo id."""
    existing = _mysql_get_user_by_id(user_id)
    if not existing:
        return None
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('DELETE FROM users WHERE id=%s', (int(user_id),))
        conn.commit()
        return existing
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_ensure_sinhvien_scores_personal_columns():
    """Đảm bảo bảng sinhvien_scores có các cột thông tin cá nhân cần thiết.

    Dùng ALTER TABLE và bỏ qua lỗi nếu cột đã tồn tại.
    """
    conn = _get_mysql_connection()
    try:
        cur = conn.cursor()
        for col_name, col_def in (
            ('Lop', 'VARCHAR(50) NULL'),
            ('Nganh', 'VARCHAR(100) NULL'),
        ):
            try:
                cur.execute(f'ALTER TABLE sinhvien_scores ADD COLUMN `{col_name}` {col_def}')
                conn.commit()
            except Exception:
                # ignore if column exists or ALTER fails
                pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_list_classes_from_table() -> list[str] | None:
    """Return classes from `classes` table if it exists; else None."""
    conn = _get_mysql_connection()
    try:
        cur = conn.cursor()
        try:
            cur.execute('SELECT class_name FROM classes ORDER BY class_name')
        except Exception:
            return None
        rows = cur.fetchall() or []
        return [str(r[0]) for r in rows if r and r[0] is not None and str(r[0]).strip() != '']
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_class_exists_in_table(class_name: str) -> bool | None:
    """Return True/False if `classes` table exists, else None."""
    class_name = (class_name or '').strip()
    if not class_name:
        return False
    conn = _get_mysql_connection()
    try:
        cur = conn.cursor()
        try:
            cur.execute('SELECT COUNT(*) FROM classes WHERE class_name = %s', (class_name,))
        except Exception:
            return None
        return (cur.fetchone() or [0])[0] > 0
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_create_class(class_name: str) -> str:
    """Create a class in `classes` table and return normalized class name."""
    class_name = (class_name or '').strip()
    if not class_name:
        raise ValueError('Tên lớp không được để trống')

    conn = _get_mysql_connection()
    try:
        cur = conn.cursor()
        # Ensure table exists (best-effort). If it already exists, ignore.
        try:
            cur.execute(
                'CREATE TABLE IF NOT EXISTS classes (\n'
                '  id INT NOT NULL AUTO_INCREMENT,\n'
                '  class_name VARCHAR(50) NOT NULL,\n'
                '  PRIMARY KEY (id),\n'
                '  UNIQUE KEY uq_class_name (class_name)\n'
                ') ENGINE=InnoDB DEFAULT CHARSET=utf8mb4'
            )
            conn.commit()
        except Exception:
            # If CREATE fails due to permissions, we still try insert (will fail if table missing).
            pass

        try:
            cur.execute('INSERT IGNORE INTO classes (class_name) VALUES (%s)', (class_name,))
            conn.commit()
        except Exception:
            # If UNIQUE not present, fallback to manual check + insert.
            try:
                cur.execute('SELECT COUNT(*) FROM classes WHERE class_name=%s', (class_name,))
                exists = (cur.fetchone() or [0])[0] > 0
                if not exists:
                    cur.execute('INSERT INTO classes (class_name) VALUES (%s)', (class_name,))
                    conn.commit()
            except Exception as e:
                raise e

        return class_name
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_ensure_student_scores_row(
    mssv: str,
    ho_dem: str | None = None,
    ten: str | None = None,
    lop: str | None = None,
    nganh: str | None = None,
):
    """Đảm bảo sinhvien_scores có dòng cho MSSV (tạo nếu chưa có).

    Insert/update các cột cơ bản MSSV, Ho_dem, Ten và (nếu có) Lop, Nganh.
    """
    mssv = (mssv or '').strip()
    if not mssv:
        raise ValueError('MSSV không được để trống')

    # Nếu DB thiếu cột Lop/Nganh thì tự bổ sung.
    try:
        _mysql_ensure_sinhvien_scores_personal_columns()
    except Exception:
        pass

    conn = _get_mysql_connection()
    try:
        cur = conn.cursor()
        cur.execute('SELECT COUNT(*) FROM sinhvien_scores WHERE MSSV = %s', (mssv,))
        exists = (cur.fetchone() or [0])[0] > 0
        if exists:
            # Nếu đã có, chỉ update họ tên khi provided.
            updates = {}
            if ho_dem is not None and str(ho_dem).strip() != '':
                updates['Ho_dem'] = str(ho_dem).strip()
            if ten is not None and str(ten).strip() != '':
                updates['Ten'] = str(ten).strip()
            if lop is not None and str(lop).strip() != '':
                updates['Lop'] = str(lop).strip()
            if nganh is not None and str(nganh).strip() != '':
                updates['Nganh'] = str(nganh).strip()
            if updates:
                set_clause = ', '.join([f'`{k}`=%s' for k in updates.keys()])
                values = list(updates.values()) + [mssv]
                cur.execute(f'UPDATE sinhvien_scores SET {set_clause} WHERE MSSV=%s', values)
                conn.commit()
            return 'exists'

        cols = ['MSSV']
        vals = [mssv]
        if ho_dem is not None and str(ho_dem).strip() != '':
            cols.append('Ho_dem')
            vals.append(str(ho_dem).strip())
        if ten is not None and str(ten).strip() != '':
            cols.append('Ten')
            vals.append(str(ten).strip())

        if lop is not None and str(lop).strip() != '':
            cols.append('Lop')
            vals.append(str(lop).strip())
        if nganh is not None and str(nganh).strip() != '':
            cols.append('Nganh')
            vals.append(str(nganh).strip())

        col_sql = ', '.join([f'`{c}`' for c in cols])
        ph_sql = ', '.join(['%s'] * len(cols))
        cur.execute(f'INSERT INTO sinhvien_scores ({col_sql}) VALUES ({ph_sql})', tuple(vals))
        conn.commit()
        return 'insert'
    finally:
        try:
            conn.close()
        except Exception:
            pass

# API lấy toàn bộ dữ liệu sinh viên từ MySQL
@app.route('/api/sinhvien_scores')
def api_sinhvien_scores():
    # Sensitive endpoint: only allow staff sessions.
    try:
        role = str(session.get('role') or '').strip().lower()
    except Exception:
        role = ''
    try:
        ident = session.get('mssv')
    except Exception:
        ident = None
    if not ident:
        return jsonify({'error': 'unauthorized'}), 401
    if role not in ['teacher', 'admin']:
        return jsonify({'error': 'forbidden'}), 403

    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM sinhvien_scores')
        columns = [desc[0] for desc in cursor.description]
        data = [dict(zip(columns, row)) for row in cursor.fetchall()]
        return jsonify(data)
    finally:
        try:
            conn.close()
        except Exception:
            pass

@app.route('/login', methods=['GET'])
def login_page():
    return render_template('login.html')

jwt = JWTManager(app)
## Initialize predictor

def add_user(mssv, password):
    # Chỉ lưu vào MySQL (XAMPP).
    _mysql_upsert_user(mssv, password, role='student')


def update_password(mssv, new_password):
    # Chỉ update ở MySQL.
    updated = _mysql_update_password(mssv, new_password)
    if not updated:
        raise ValueError('Không tìm thấy tài khoản để đổi mật khẩu')


def check_user(mssv, password):
    # Chỉ check trên MySQL.
    user = _mysql_get_user_by_username(mssv)
    return bool(user and _verify_password(user.get('password'), password))

def get_scores():
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM sinhvien_scores')
        columns = [desc[0] for desc in cursor.description]
        data = [dict(zip(columns, row)) for row in cursor.fetchall()]
        return data
    finally:
        try:
            conn.close()
        except Exception:
            pass

def get_student_scores(mssv):
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM sinhvien_scores WHERE MSSV = %s', (mssv,))
        columns = [desc[0] for desc in cursor.description]
        row = cursor.fetchone()
        if not row:
            return None
        scores = dict(zip(columns, row))
        # Chỉ lấy các môn học (bỏ MSSV, Ho_dem, Ten)
        result = {k: v for k, v in scores.items() if k not in ['MSSV', 'Ho_dem', 'Ten'] and v is not None}
        return result
    finally:
        try:
            conn.close()
        except Exception:
            pass

def update_student_scores(mssv, updates):
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        # Tạo câu lệnh UPDATE động
        set_clause = ', '.join([f"{k}=%s" for k in updates.keys()])
        values = list(updates.values()) + [mssv]
        sql = f"UPDATE sinhvien_scores SET {set_clause} WHERE MSSV=%s"
        cursor.execute(sql, values)
        conn.commit()
        return True
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _session_role_lower():
    try:
        return str(session.get('role') or '').strip().lower()
    except Exception:
        return ''


def _session_identity() -> str | None:
    """Return the current logged-in identity from session (username/mssv)."""
    try:
        ident = str(session.get('mssv') or '').strip()
        return ident or None
    except Exception:
        return None


def _teacher_allowed_classes() -> list[str]:
    """Return allowed homeroom classes for current teacher.

    For non-teacher roles, returns an empty list.
    """
    if _session_role_lower() != 'teacher':
        return []

    username = _session_identity()
    if not username:
        return []

    prof = _mysql_get_teacher_profile(username) or {}
    return _parse_homeroom_classes(prof.get('homeroom_classes'))


def _parse_homeroom_classes(raw) -> list[str]:
    """Parse homeroom_classes value from DB into a normalized list[str].

    Accepts: list/tuple, JSON string (preferred), or comma-separated string.
    Returns a de-duplicated list preserving order.
    """
    if raw is None:
        return []

    if isinstance(raw, (list, tuple)):
        vals = [str(x).strip() for x in raw if str(x).strip()]
    else:
        s = str(raw).strip()
        if not s:
            return []
        try:
            loaded = json.loads(s)
            if isinstance(loaded, (list, tuple)):
                vals = [str(x).strip() for x in loaded if str(x).strip()]
            else:
                vals = [str(loaded).strip()] if str(loaded).strip() else []
        except Exception:
            vals = [x.strip() for x in s.split(',') if x.strip()]

    seen = set()
    out: list[str] = []
    for v in vals:
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _admin_guard_redirect():
    """Chỉ cho phép admin truy cập (role trong session == 'admin')."""
    try:
        mssv = session.get('mssv')
    except Exception:
        mssv = None
    if not mssv:
        return redirect('/login_teacher')
    if _session_role_lower() != 'admin':
        return redirect('/')
    return None


def _mysql_get_student_scores_row(mssv: str):
    """Lấy đầy đủ 1 dòng sinhvien_scores theo MSSV (dict) hoặc None."""
    conn = _get_mysql_connection()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute('SELECT * FROM sinhvien_scores WHERE MSSV = %s LIMIT 1', (mssv,))
        return cur.fetchone()
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _mysql_upsert_student_scores(mssv: str, ho_dem, ten, score_updates: dict):
    """Insert nếu chưa có MSSV, còn có rồi thì UPDATE các môn học.

    Chỉ cho phép update các cột nằm trong predictor.subject_columns (whitelist),
    nhằm tránh SQL injection từ key.
    """
    mssv = (mssv or '').strip()
    if not mssv:
        raise ValueError('MSSV không được để trống')

    allowed_subjects = set(getattr(predictor, 'subject_columns', []) or [])
    cleaned_updates = {}
    for k, v in (score_updates or {}).items():
        if k not in allowed_subjects:
            continue
        if v is None or v == '':
            continue
        cleaned_updates[k] = v

    conn = _get_mysql_connection()
    try:
        cur = conn.cursor()
        cur.execute('SELECT COUNT(*) FROM sinhvien_scores WHERE MSSV = %s', (mssv,))
        exists = (cur.fetchone() or [0])[0] > 0

        if not exists:
            cols = ['MSSV']
            vals = [mssv]
            if ho_dem:
                cols.append('Ho_dem')
                vals.append(ho_dem)
            if ten:
                cols.append('Ten')
                vals.append(ten)
            for col, val in cleaned_updates.items():
                cols.append(col)
                vals.append(val)

            col_sql = ', '.join([f'`{c}`' for c in cols])
            ph_sql = ', '.join(['%s'] * len(cols))
            cur.execute(f'INSERT INTO sinhvien_scores ({col_sql}) VALUES ({ph_sql})', tuple(vals))
            conn.commit()
            return 'insert'

        update_cols = {}
        if ho_dem:
            update_cols['Ho_dem'] = ho_dem
        if ten:
            update_cols['Ten'] = ten
        update_cols.update(cleaned_updates)

        if not update_cols:
            return 'noop'

        set_clause = ', '.join([f'`{c}`=%s' for c in update_cols.keys()])
        values = list(update_cols.values()) + [mssv]
        cur.execute(f'UPDATE sinhvien_scores SET {set_clause} WHERE MSSV=%s', values)
        conn.commit()
        return 'update'
    finally:
        try:
            conn.close()
        except Exception:
            pass

def get_student_by_mssv(mssv):
    """Tìm kiếm thông tin sinh viên theo MSSV và trả về đầy đủ thông tin"""
    try:
        conn = _get_mysql_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM sinhvien_scores WHERE MSSV = %s', (mssv,))
            columns = [desc[0] for desc in cursor.description]
            row = cursor.fetchone()
        finally:
            try:
                conn.close()
            except Exception:
                pass
        
        if not row:
            return None
            
        student_data = dict(zip(columns, row))
        
        # Tạo tên đầy đủ
        ho_dem = student_data.get('Ho_dem', '') or ''
        ten = student_data.get('Ten', '') or ''
        full_name = f"{ho_dem} {ten}".strip()

        # Lấy thêm các trường lớp, ngành
        lop = student_data.get('Lop', '') if 'Lop' in student_data else ''
        nganh = student_data.get('Nganh', '') if 'Nganh' in student_data else ''

        # Xác định năm học từ MSSV nếu có
        mssv_str = str(student_data.get('MSSV', ''))
        nam = ''
        if len(mssv_str) >= 2:
            dau_so = mssv_str[:2]
            if dau_so == '19':
                nam = 'Năm 6'
            elif dau_so == '20':
                nam = 'Năm 5'
            elif dau_so == '21':
                nam = 'Năm 4'
            elif dau_so == '22':
                nam = 'Năm 3'
            elif dau_so == '23':
                nam = 'Năm 2'
            elif dau_so == '24':
                nam = 'Năm 1'
            else:
                nam = student_data.get('Nam', '') if 'Nam' in student_data else ''
        else:
            nam = student_data.get('Nam', '') if 'Nam' in student_data else ''

        # Tách thông tin cá nhân và điểm số
        personal_info = {
            'mssv': student_data.get('MSSV'),
            'ho_dem': ho_dem,
            'ten': ten,
            'full_name': full_name,
            'lop': lop,
            'nganh': nganh,
            'nam': nam
        }

        # Lấy điểm các môn học (bỏ thông tin cá nhân)
        scores = {k: v for k, v in student_data.items() 
                 if k not in ['MSSV', 'Ho_dem', 'Ten', 'Lop', 'Nganh', 'Nam'] and v is not None}

        return {
            'personal_info': personal_info,
            'scores': scores
        }
        
    except Exception as e:
        print(f"Error getting student by MSSV: {e}")
        return None
# Load trained models

# Function to save prediction history to MySQL
def save_prediction_history(mssv, input_data, prediction_result, prediction_with_toeic, analysis_result=None, analysis_summary=None):
    # Save all labels and probabilities for prediction_result
    all_labels = {}
    if isinstance(prediction_result, dict):
        rf_probs = prediction_result.get('xgb_probabilities', {})
        for label, prob in rf_probs.items():
            all_labels[label] = prob
    # Save all labels and probabilities for prediction_with_toeic
    all_toeic_labels = {}
    if isinstance(prediction_with_toeic, dict):
        with_toeic = prediction_with_toeic.get('with_toeic', {})
        toeic_probs = with_toeic.get('probabilities', {})
        for label, prob in toeic_probs.items():
            all_toeic_labels[label] = prob
    conn = _get_mysql_connection()
    cursor = conn.cursor()
    # Ensure the DB has the 'analysis_result' column; add if missing (safe to ignore error if exists)
    try:
        try:
            cursor.execute('ALTER TABLE prediction_history ADD COLUMN analysis_result TEXT')
            conn.commit()
        except Exception:
            # ignore if column exists or ALTER fails
            pass
        try:
            cursor.execute('ALTER TABLE prediction_history ADD COLUMN analysis_summary TEXT')
            conn.commit()
        except Exception:
            pass
    except Exception:
        pass
    cursor.execute('''
        INSERT INTO prediction_history (mssv, input_data, prediction_result, prediction_with_toeic, analysis_result, analysis_summary)
        VALUES (%s, %s, %s, %s, %s, %s)
    ''', (
        mssv,
        json.dumps(input_data, ensure_ascii=False),
        json.dumps(all_labels, ensure_ascii=False),
        json.dumps(all_toeic_labels, ensure_ascii=False),
        json.dumps(analysis_result, ensure_ascii=False) if analysis_result is not None else None,
        analysis_summary
    ))
    conn.commit()
    history_id = None
    try:
        history_id = int(getattr(cursor, 'lastrowid', None) or 0) or None
    except Exception:
        history_id = None
    try:
        conn.close()
    except Exception:
        pass
    return history_id
@app.route('/register', methods=['POST'])
def register():
    # Registration is risky on public Internet (account enumeration/abuse).
    # Default: disabled in production unless explicitly enabled.
    env_prod = (os.getenv('FLASK_ENV') or '').strip().lower() == 'production'
    allow_register = (os.getenv('ALLOW_REGISTER', '0').strip() == '1')
    if env_prod and not allow_register:
        return jsonify({'msg': _('Đăng ký đang tạm tắt')}), 403

    mssv = request.json.get('mssv')
    password = request.json.get('password', '1')
    if not mssv:
        return jsonify({'msg': _('MSSV không được để trống')}), 400
    add_user(mssv, password)
    return jsonify({'msg': _('Đăng ký thành công')}), 201

@app.route('/login', methods=['POST'])
def login():
    mssv = request.json.get('mssv')
    password = request.json.get('password')
    if not mssv or not password:
        return jsonify({'msg': _('Vui lòng nhập đầy đủ tài khoản và mật khẩu')}), 400

    # Xác thực qua MySQL.
    role = 'student'
    try:
        user = _mysql_get_user_by_username(mssv)
        if not user:
            return jsonify({'msg': _('Sai tài khoản hoặc mật khẩu')}), 401
        role = (user.get('role') or 'student').strip() or 'student'
        # Chỉ cho phép login sinh viên qua trang /login
        if str(role).lower() != 'student':
            return jsonify({'msg': _('Tài khoản này không phải sinh viên. Vui lòng dùng đăng nhập dành cho Quản trị viên - Giảng viên.')}), 403
        if not _verify_password(user.get('password'), password):
            return jsonify({'msg': _('Sai tài khoản hoặc mật khẩu')}), 401
    except Exception:
        return jsonify({'msg': _('Không kết nối được MySQL. Vui lòng kiểm tra XAMPP/MySQL.')}), 500

    access_token = create_access_token(identity=mssv)
    session['mssv'] = mssv
    session['role'] = role
    fullname = _mysql_get_student_fullname(mssv) or ''
    return jsonify(access_token=access_token, role=role, fullname=fullname, redirect_url='/')


@app.route('/login_teacher', methods=['GET'])
def login_teacher_page():
    # Serve separate login page for teachers
    return render_template('login_teacher.html')


@app.route('/login_teacher', methods=['POST'])
def login_teacher():
    data = request.json or {}
    username = data.get('username')
    password = data.get('password')
    if not username or not password:
        return jsonify({'msg': _('Vui lòng nhập đầy đủ tài khoản và mật khẩu')}), 400

    try:
        user = _mysql_get_user_by_username(username)
        if not user:
            return jsonify({'msg': _('Sai tài khoản hoặc mật khẩu')}), 401
        role = (user.get('role') or '').strip() or 'teacher'
        # Chỉ cho phép teacher/admin qua trang này
        if str(role).lower() == 'student':
            return jsonify({'msg': _('Tài khoản này là sinh viên. Vui lòng dùng trang đăng nhập sinh viên.')}), 403
        if not _verify_password(user.get('password'), password):
            return jsonify({'msg': _('Sai tài khoản hoặc mật khẩu')}), 401

        access_token = create_access_token(identity=username)
        session['mssv'] = username
        session['role'] = role
        role_lower = str(role).lower()
        # Staff (teacher/admin) lands on the main prediction page.
        # Admin can navigate to admin pages via sidebar links.
        redirect_url = '/'
        fullname = _mysql_get_teacher_fullname(username) or ''
        return jsonify({'access_token': access_token, 'role': role, 'fullname': fullname, 'redirect_url': redirect_url})
    except Exception as e:
        return jsonify({'msg': _('Lỗi server: %(error)s', error=str(e))}), 500

@app.route('/change_password', methods=['GET', 'POST'])
def change_password_page():
    """Đổi mật khẩu (hỗ trợ form HTML và JSON).

    - Với giao diện web (form submit): dùng session để xác định tài khoản.
    - Với client gọi API JSON: trả JSON (cũng dùng session hiện tại).
    """
    mssv = session.get('mssv')
    role = (session.get('role') or '').strip().lower()

    if request.method == 'GET':
        if not mssv:
            # Nếu chưa đăng nhập, điều hướng về trang đăng nhập phù hợp
            return redirect('/login_teacher' if role in ['teacher', 'admin'] else '/login')
        return render_template('change_password.html')

    # POST
    if not mssv:
        # Không có session đăng nhập
        if request.is_json:
            return jsonify({'msg': _('Vui lòng đăng nhập trước')}), 401
        return redirect('/login')

    payload = request.json if request.is_json else request.form
    old_password = (payload.get('old_password') or '').strip()
    new_password = (payload.get('new_password') or '').strip()
    confirm_password = (payload.get('confirm_password') or '').strip()

    # Require all fields
    if not old_password or not new_password or not confirm_password:
        msg = _('Vui lòng nhập đầy đủ mật khẩu hiện tại, mật khẩu mới và xác nhận mật khẩu mới.')
        if request.is_json:
            return jsonify({'msg': msg}), 400
        return render_template('change_password.html', error=msg)

    if confirm_password != new_password:
        msg = _('Mật khẩu xác nhận không khớp')
        if request.is_json:
            return jsonify({'msg': msg}), 400
        return render_template('change_password.html', error=msg)

    policy_error = _validate_password_policy(new_password)
    if policy_error:
        if request.is_json:
            return jsonify({'msg': policy_error}), 400
        return render_template('change_password.html', error=policy_error)

    # Always verify current password
    try:
        user = _mysql_get_user_by_username(mssv)
        if not user:
            raise ValueError(_('Không tìm thấy tài khoản'))

        if not _verify_password(user.get('password'), old_password):
            msg = _('Mật khẩu hiện tại không đúng')
            if request.is_json:
                return jsonify({'msg': msg}), 400
            return render_template('change_password.html', error=msg)

        update_password(mssv, new_password)
    except Exception as e:
        if request.is_json:
            return jsonify({'msg': _('Lỗi đổi mật khẩu: %(error)s', error=str(e))}), 500
        return render_template('change_password.html', error=_('Lỗi đổi mật khẩu: %(error)s', error=str(e)))

    if request.is_json:
        return jsonify({'msg': _('Đổi mật khẩu thành công')})
    return render_template('change_password.html', msg=_('Đổi mật khẩu thành công'))

@app.route('/scores', methods=['GET'])
@jwt_required()
def get_my_scores():
    mssv = get_jwt_identity()
    scores = get_student_scores(mssv)
    if not scores:
        return jsonify({'msg': _('Không tìm thấy sinh viên')}), 404
    return jsonify(scores)

@app.route('/scores', methods=['POST'])
@jwt_required()
def update_my_scores():
    return jsonify({'msg': _('Không được phép cập nhật điểm mới')}), 403
    return jsonify({'msg': 'Không tìm thấy sinh viên'}), 404

@app.route('/api/student/<mssv>', methods=['GET'])
@jwt_required(optional=True)
def get_student_info(mssv):
    """API để lấy thông tin sinh viên theo MSSV.

    IMPORTANT: For public/production deployments, this endpoint should not be
    publicly accessible because it returns score data.

    Control flags:
    - FLASK_ENV=production: enable protection by default
    - PUBLIC_STUDENT_LOOKUP=1: explicitly allow public lookup (NOT recommended)
    """
    env_prod = (os.getenv('FLASK_ENV') or '').strip().lower() == 'production'
    public_lookup = (os.getenv('PUBLIC_STUDENT_LOOKUP', '0').strip() == '1')

    # In production, require authentication unless explicitly allowed.
    if env_prod and not public_lookup:
        jwt_ident = None
        try:
            jwt_ident = get_jwt_identity()
        except Exception:
            jwt_ident = None

        try:
            sess_mssv = session.get('mssv')
        except Exception:
            sess_mssv = None
        try:
            sess_role = str(session.get('role') or '').strip().lower()
        except Exception:
            sess_role = ''

        # Admin can view any student; student can only view themselves.
        if sess_role == 'admin':
            pass
        elif sess_role == 'student' and str(sess_mssv) == str(mssv):
            pass
        elif jwt_ident and str(jwt_ident) == str(mssv):
            pass
        else:
            return jsonify({'error': 'unauthorized'}), 401

    try:
        student_data = get_student_by_mssv(mssv)
        if not student_data:
            return jsonify({'error': _('Không tìm thấy sinh viên với MSSV này')}), 404
        # Trả về phẳng cho client dễ dùng
        personal = student_data['personal_info']
        nam_raw = personal.get('nam', '') or ''
        return jsonify({
            'mssv': personal.get('mssv', ''),
            'ho_dem': personal.get('ho_dem', ''),
            'ten': personal.get('ten', ''),
            'full_name': personal.get('full_name', ''),
            'lop': personal.get('lop', ''),
            'nganh': personal.get('nganh', ''),
            # Localize student year for display (e.g. "Năm 4" -> "Year 4" in EN)
            'nam': _(nam_raw) if nam_raw else '',
            'nam_raw': nam_raw,
            'scores': student_data.get('scores', {})
        })
        
    except Exception as e:
        return jsonify({'error': _('Lỗi server: %(error)s', error=str(e))}), 500


def _teacher_guard_json():
    """Require a logged-in teacher session for JSON endpoints."""
    ident = _session_identity()
    if not ident:
        return jsonify({'error': _('Vui lòng đăng nhập trước')}), 401
    # Treat admin as staff too (admin inherits teacher capabilities).
    if _session_role_lower() not in ['teacher', 'admin']:
        return jsonify({'error': _('Không có quyền truy cập')}), 403
    return None


def _teacher_require_allowed_class(student_class: str | None):
    # Admin can access all classes.
    if _session_role_lower() == 'admin':
        return None

    allowed = _teacher_allowed_classes()
    if not allowed:
        return jsonify({'error': _('Bạn chưa được gán lớp chủ nhiệm')}), 403

    cls = (student_class or '').strip()
    if not cls:
        return jsonify({'error': _('Không xác định được lớp của sinh viên')}), 403

    if cls not in allowed:
        return jsonify({'error': _('Bạn không có quyền truy cập sinh viên lớp này')}), 403
    return None


@app.route('/api/teacher/student/<mssv>', methods=['GET'])
def teacher_get_student_info(mssv):
    """Teacher-only API to load student info + scores by MSSV (homeroom-enforced)."""
    guard = _teacher_guard_json()
    if guard:
        return guard

    role = _session_role_lower()

    try:
        student_data = get_student_by_mssv(mssv)
        if not student_data:
            return jsonify({'error': _('Không tìm thấy sinh viên với MSSV này')}), 404

        personal = student_data['personal_info']
        # Admin can access all classes; teacher is homeroom-enforced.
        if role == 'teacher':
            cls_guard = _teacher_require_allowed_class(personal.get('lop'))
            if cls_guard:
                return cls_guard

        nam_raw = personal.get('nam', '') or ''
        return jsonify({
            'mssv': personal.get('mssv', ''),
            'ho_dem': personal.get('ho_dem', ''),
            'ten': personal.get('ten', ''),
            'full_name': personal.get('full_name', ''),
            'lop': personal.get('lop', ''),
            'nganh': personal.get('nganh', ''),
            'nam': _(nam_raw) if nam_raw else '',
            'nam_raw': nam_raw,
            'scores': student_data.get('scores', {})
        })
    except Exception as e:
        return jsonify({'error': _('Lỗi server: %(error)s', error=str(e))}), 500


def _predict_student_by_mssv_core(
    mssv: str,
    additional_scores: dict | None,
    *,
    student_data: dict | None = None,
    save_history: bool = True,
):
    """Core prediction logic for a specific student (DB scores + additional overrides)."""
    additional_scores = additional_scores or {}

    if not mssv:
        return None, jsonify({'error': _('MSSV không được để trống')}), 400

    if student_data is None:
        student_data = get_student_by_mssv(mssv)
    if not student_data:
        return None, jsonify({'error': _('Không tìm thấy sinh viên với MSSV này')}), 404

    # Kết hợp điểm từ database và điểm bổ sung
    input_scores: dict = {}

    # Thêm điểm từ database
    for subject, score in (student_data.get('scores') or {}).items():
        if score is None or score == '':
            continue
        try:
            if subject == 'TOEIC':
                if str(score).lower() in ['đạt', 'dat', '1', 'pass', 'true']:
                    input_scores[subject] = 1
                elif str(score).lower() in ['không đạt', 'khong dat', '0', 'fail', 'false']:
                    input_scores[subject] = 0
            else:
                score_float = float(score)
                if predictor.validate_score(subject, score_float):
                    input_scores[subject] = score_float
        except (ValueError, TypeError):
            continue

    # Thêm điểm bổ sung (ghi đè nếu trùng)
    for subject, score_str in (additional_scores or {}).items():
        if not score_str or not str(score_str).strip():
            continue
        try:
            if subject == 'TOEIC':
                if str(score_str).lower() in ['đạt', 'dat', '1', 'pass']:
                    input_scores[subject] = 1
                elif str(score_str).lower() in ['không đạt', 'khong dat', '0', 'fail']:
                    input_scores[subject] = 0
            else:
                score = float(score_str)
                if predictor.validate_score(subject, score):
                    input_scores[subject] = score
        except (ValueError, TypeError):
            continue

    if not input_scores:
        return student_data, jsonify({'error': _('Không có điểm hợp lệ để dự đoán. Lưu ý: KLTN chỉ nhận điểm từ 1.5-4.0.')}), 400

    # Thực hiện dự đoán bằng XGBoost
    xgb_pred, xgb_probs, _, _ = _xgb_predict_for_response(input_scores)

    # Map prediction to graduation_status, graduation_type, is_graduated
    graduation_status = str(xgb_pred)
    graduation_type = ''
    is_graduated = False
    s = graduation_status.lower()
    if 'giỏi' in s or 'gioi' in s:
        graduation_type = 'Giỏi'
        is_graduated = True
    elif 'khá' in s or 'kha' in s:
        graduation_type = 'Khá'
        is_graduated = True
    elif 'trung bình' in s or 'trung binh' in s:
        graduation_type = 'Trung bình'
        is_graduated = True
    elif 'đình chỉ' in s or 'dinh chi' in s:
        graduation_type = 'Đình chỉ'
        is_graduated = False
    elif 'không hoàn thành' in s or 'khong hoan thanh' in s:
        graduation_type = 'Không hoàn thành'
        is_graduated = False
    elif 'toeic' in s and ('không' in s or 'khong' in s or 'thiếu' in s or 'thieu' in s):
        graduation_type = 'Thiếu TOEIC'
        is_graduated = False
    else:
        graduation_type = graduation_status
        is_graduated = False

    toeic_comparison = _compute_toeic_comparison(input_scores)

    response = {
        'success': True,
        'student_info': student_data['personal_info'],
        'input_scores': input_scores,
        'xgb_prediction': xgb_pred,
        'xgb_probabilities': xgb_probs,
        'graduation_status': graduation_status,
        'graduation_type': graduation_type,
        'is_graduated': is_graduated,
        'toeic_comparison': toeic_comparison,
    }

    # Gợi ý cải thiện (lật nhãn / nâng bậc) theo bước +0.5
    target_level, suggestions = _build_future_attention_suggestions(input_scores, graduation_status, xgb_probs)
    response['target_level'] = target_level
    response['future_attention_suggestions'] = suggestions

    if save_history:
        # Lưu lịch sử dự đoán vào MySQL
        save_prediction_history(
            mssv=mssv,
            input_data=input_scores,
            prediction_result={
                'xgb_prediction': xgb_pred,
                'xgb_probabilities': xgb_probs,
                'graduation_status': graduation_status,
                'graduation_type': graduation_type,
                'is_graduated': is_graduated,
            },
            prediction_with_toeic=toeic_comparison,
            analysis_result=None,
            analysis_summary=graduation_status,
        )

    return student_data, response, 200

@app.route('/api/predict_student', methods=['POST'])
def predict_single_student():
    """API để dự đoán kết quả cho một sinh viên cụ thể"""
    try:
        data = request.json or {}
        mssv = (data.get('mssv') or '').strip()
        additional_scores = data.get('additional_scores', {}) or {}

        _, resp, status = _predict_student_by_mssv_core(mssv, additional_scores)
        if status != 200:
            return resp, status
        return jsonify(resp)
        
    except Exception as e:
        return jsonify({'error': f'Lỗi xử lý: {str(e)}'}), 500


@app.route('/api/teacher/predict_student', methods=['POST'])
def teacher_predict_single_student():
    """Teacher-only prediction for a specific student (homeroom-enforced)."""
    guard = _teacher_guard_json()
    if guard:
        return guard

    role = _session_role_lower()

    try:
        data = request.json or {}
        mssv = (data.get('mssv') or '').strip()
        additional_scores = data.get('additional_scores', {}) or {}
        # Load student first to enforce homeroom before saving history.
        student_data = get_student_by_mssv(mssv)
        if not student_data:
            return jsonify({'error': _('Không tìm thấy sinh viên với MSSV này')}), 404

        personal = (student_data.get('personal_info') or {})
        # Admin can access all classes; teacher is homeroom-enforced.
        if role == 'teacher':
            cls_guard = _teacher_require_allowed_class(personal.get('lop'))
            if cls_guard:
                return cls_guard

        _, resp, status = _predict_student_by_mssv_core(
            mssv,
            additional_scores,
            student_data=student_data,
            save_history=True,
        )
        if status != 200:
            return resp, status
        return jsonify(resp)
    except Exception as e:
        return jsonify({'error': _('Lỗi server: %(error)s', error=str(e))}), 500

# (removed duplicate /change_password GET route; handled above)
# Tạo thư mục uploads nếu chưa tồn tại
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

def allowed_file(filename):
    """Kiểm tra file có phần mở rộng hợp lệ"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Initialize predictor
predictor = XGBoostGraduationFramework()

# Use split-models only (10 files in splits/ apply for all)
script_dir = os.path.dirname(os.path.abspath(__file__))

from predictor import load_xgboost_splits_models
split_bundle = load_xgboost_splits_models(os.path.join(script_dir, 'models', 'xgb_splits'))
if split_bundle is not None:
    predictor = split_bundle
else:
    splits_dir = os.path.join(script_dir, 'splits')
    if not os.path.isdir(splits_dir):
        raise RuntimeError(f"Không tìm thấy thư mục splits: {splits_dir}")
    print("Split XGBoost models not found. Training split models...")
    from predictor import train_and_save_xgboost_splits
    predictor = train_and_save_xgboost_splits(splits_dir=splits_dir)



def _xgb_predict_for_response(scores: dict):
    """Return (pred_label, probabilities_dict, max_label, max_prob) with JSON-safe types."""
    pred, probs = predictor.predict(scores)
    if hasattr(pred, 'item'):
        pred = pred.item()
    probs = {k: float(v) for k, v in (probs or {}).items()}
    max_label = None
    max_prob = None
    if probs:
        max_label = max(probs, key=lambda k: probs[k])
        max_prob = float(probs[max_label])
    return pred, probs, max_label, max_prob


def _is_graduated_label(label: str) -> bool:
    if not label:
        return False
    s = str(label).lower()
    if ('giỏi' in s or 'gioi' in s or 'khá' in s or 'kha' in s or 'trung bình' in s or 'trung binh' in s):
        return True
    return False


def _compute_toeic_comparison(input_scores: dict):
    """Compute probabilities for with TOEIC=1 vs without TOEIC (removed).

    Returns None when it cannot be computed (e.g., not enough data).
    """
    try:
        base = dict(input_scores or {})

        # Without TOEIC
        without_scores = dict(base)
        without_scores.pop('TOEIC', None)

        # With TOEIC assumed as pass
        with_scores = dict(base)
        with_scores['TOEIC'] = 1

        # Need at least one feature to predict
        if not with_scores:
            return None

        # Always try to compute the "with TOEIC" scenario.
        try:
            with_pred, with_probs, with_max_label, with_max_prob = _xgb_predict_for_response(with_scores)
        except Exception:
            return None

        without_pred = None
        without_probs = {}
        without_max_label = None
        without_max_prob = None

        # "Without TOEIC" is best-effort: if model requires TOEIC feature, keep it empty.
        if without_scores:
            try:
                without_pred, without_probs, without_max_label, without_max_prob = _xgb_predict_for_response(without_scores)
            except Exception:
                without_pred = None
                without_probs = {}
                without_max_label = None
                without_max_prob = None

        status_change = (str(with_pred) != str(without_pred)) if without_pred is not None else False
        improves_graduation = False
        if without_pred is not None:
            improves_graduation = (not _is_graduated_label(without_pred)) and _is_graduated_label(with_pred)

        probability_difference = 0.0
        if (with_max_prob is not None) and (without_max_prob is not None):
            probability_difference = float(with_max_prob) - float(without_max_prob)

        return {
            'with_toeic': {
                'prediction': with_pred,
                'probabilities': with_probs,
                'max_label': with_max_label,
                'max_probability': with_max_prob
            },
            'without_toeic': {
                'prediction': without_pred,
                'probabilities': without_probs,
                'max_label': without_max_label,
                'max_probability': without_max_prob
            },
            'toeic_impact': {
                'status_change': status_change,
                'improves_graduation': improves_graduation,
                'probability_difference': probability_difference
            }
        }
    except Exception:
        return None


def _label_rank(label: str) -> int:
    """Higher is better. 0 = not graduated/overdue/suspended."""
    if not label:
        return 0
    s = str(label).lower()
    # Overdue / not-graduated labels often still contain the phrase "tốt nghiệp"
    # (e.g. "Vượt quá thời hạn tốt nghiệp ..."), so exclude them first.
    overdue_markers = [
        'vượt quá', 'vuot qua',
        'không hoàn thành', 'khong hoan thanh',
        'không đạt toeic', 'khong dat toeic',
        'đình chỉ', 'dinh chi'
    ]
    if any(m in s for m in overdue_markers):
        return 0
    if 'tốt nghiệp' in s or 'tot nghiep' in s:
        if 'giỏi' in s or 'gioi' in s:
            return 3
        if 'khá' in s or 'kha' in s:
            return 2
        if 'trung bình' in s or 'trung binh' in s:
            return 1
        # generic "Tốt nghiệp" without level
        return 1
    return 0


def _pick_target_label(current_label: str) -> str | None:
    """Pick the next desired label.

    - If not graduated: target is Tốt nghiệp - Trung bình
    - If Trung bình: target is Tốt nghiệp - Khá
    - If Khá: target is Tốt nghiệp - Giỏi
    - If Giỏi: None
    """
    r = _label_rank(current_label)
    if r <= 0:
        return 'Tốt nghiệp - Trung bình'
    if r == 1:
        return 'Tốt nghiệp - Khá'
    if r == 2:
        return 'Tốt nghiệp - Giỏi'
    return None


def _resolve_target_label_available(target_label: str | None) -> str | None:
    if not target_label:
        return None
    try:
        classes_attr = getattr(getattr(predictor, 'label_encoder', None), 'classes_', None)
        classes = list(classes_attr) if classes_attr is not None else []
        if target_label in classes:
            return target_label
        # fallback: any class that contains key parts
        t = target_label.lower()
        candidates = [c for c in classes if t in str(c).lower()]
        if candidates:
            return candidates[0]
        if 'tốt nghiệp' in t or 'tot nghiep' in t:
            candidates = [c for c in classes if 'tốt nghiệp' in str(c).lower() or 'tot nghiep' in str(c).lower()]
            if candidates:
                # prefer the lowest level graduation label as safer target
                pref = ['tốt nghiệp - trung bình', 'tốt nghiệp - khá', 'tốt nghiệp - giỏi', 'tốt nghiệp']
                for p in pref:
                    for c in candidates:
                        if p in str(c).lower():
                            return c
                return candidates[0]
    except Exception:
        pass
    return target_label


def _important_subjects_missing(input_scores: dict) -> list:
    """Return list of important subjects that are missing in input_scores."""
    missing = []
    scores = input_scores or {}
    subs = list(getattr(predictor, 'subject_columns', []) or [])
    keywords = [
        ('TOEIC', ['toeic']),
        ('KLTN', ['kltn']),
        ('Thực tập doanh nghiệp', ['thực tập', 'thuc tap', 'doanh nghiệp', 'doanh nghiep']),
        ('Khóa luận tốt nghiệp', ['khóa luận', 'khoa luan']),
    ]

    # If exact subject exists in model columns, require it.
    for canonical, keys in keywords:
        found = None
        for s in subs:
            sl = str(s).lower()
            if any(k in sl for k in keys):
                found = s
                break
        if found is not None and found not in scores:
            missing.append(found)

    return missing


def _closest_valid_score(subject: str, value: float) -> float:
    try:
        valid = predictor.get_valid_scores(subject)
        return min(valid, key=lambda x: abs(float(x) - float(value)))
    except Exception:
        return float(value)


def _next_valid_scores(subject: str, current: float, max_steps: int = 3) -> list:
    """Get up to max_steps future scores > current using predictor valid score grid."""
    try:
        valid = [float(x) for x in predictor.get_valid_scores(subject)]
        valid = sorted(set(valid))
        cur = _closest_valid_score(subject, float(current))
        # find first index strictly greater than cur
        higher = [v for v in valid if v > float(cur)]
        return higher[:max_steps]
    except Exception:
        # fallback step +0.5
        out = []
        cur = float(current)
        for i in range(max_steps):
            cur = min(4.0, cur + 0.5)
            out.append(cur)
        return out


def _build_future_attention_suggestions(input_scores: dict, current_label: str, current_probs: dict):
    """Return (target_level, suggestions_list). Suggestions are compatible with existing UI."""
    target = _resolve_target_label_available(_pick_target_label(current_label))
    if not target:
        # already best level
        # still suggest lowest-score subjects to maintain/strengthen
        scores_only = [(k, v) for k, v in (input_scores or {}).items() if k != 'TOEIC' and isinstance(v, (int, float))]
        scores_only.sort(key=lambda kv: kv[1])
        suggestions = []
        for subject, val in scores_only[:3]:
            suggestions.append({
                'subject': subject,
                'current_score': float(val),
                'reason': 'Duy trì và nâng cao để giữ kết quả tốt nghiệp cao.',
                'importance': 0.03,
            })
        missing = _important_subjects_missing(input_scores)
        for subject in missing:
            suggestions.append({
                'subject': subject,
                'reason': 'Bổ sung điểm môn này để hệ thống đánh giá chính xác và hoàn thiện điều kiện tốt nghiệp.',
                'importance': 0.02,
            })
        return None, suggestions

    base_prob_target = float((current_probs or {}).get(target, 0.0))

    # Candidate actions
    candidates = []

    def add_candidate(actions: list, new_scores: dict):
        new_pred, new_probs, _, _ = _xgb_predict_for_response(new_scores)
        new_label = str(new_pred)
        reaches = (str(new_pred) == str(target))
        prob_target_after = float((new_probs or {}).get(target, 0.0))
        # cost: each action step is one (0.5 or TOEIC)
        cost_steps = 0
        for a in actions:
            cost_steps += int(a.get('steps', 1))
        candidates.append({
            'actions': actions,
            'new_label': new_label,
            'reaches_target': reaches,
            'prob_target_after': prob_target_after,
            'prob_target_before': base_prob_target,
            'cost_steps': cost_steps,
            'subjects_changed': len(actions),
            'rank_gain': _label_rank(new_label) - _label_rank(current_label),
        })

    base = dict(input_scores or {})

    # TOEIC action: set to pass if missing or 0
    toeic_val = base.get('TOEIC', None)
    if toeic_val is None or int(toeic_val) == 0:
        toeic_scores = dict(base)
        toeic_scores['TOEIC'] = 1
        add_candidate([
            {'subject': 'TOEIC', 'from': toeic_val, 'to': 1, 'delta': None, 'steps': 1}
        ], toeic_scores)

    # Single-subject numeric increases
    for subject, value in base.items():
        if subject == 'TOEIC':
            continue
        if not isinstance(value, (int, float)):
            continue
        future_scores = _next_valid_scores(subject, float(value), max_steps=3)
        for step_idx, new_val in enumerate(future_scores, start=1):
            if new_val <= float(value):
                continue
            new_scores = dict(base)
            new_scores[subject] = float(new_val)
            add_candidate([
                {'subject': subject, 'from': float(value), 'to': float(new_val), 'delta': float(new_val) - float(value), 'steps': step_idx}
            ], new_scores)

    # Pick best single-subject that reaches target
    reaching = [c for c in candidates if c['reaches_target']]
    best = None
    if reaching:
        reaching.sort(key=lambda c: (c['cost_steps'], c['subjects_changed'], -c['prob_target_after']))
        best = reaching[0]
    else:
        # Try 2-subject combos using top-K promising actions
        # Select top actions by prob_target_after and/or rank_gain
        candidates.sort(key=lambda c: (-c['rank_gain'], -c['prob_target_after'], c['cost_steps']))
        top = candidates[:8]
        # Build combinations from top where actions are 1-subject changes
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a1 = top[i]['actions'][0]
                a2 = top[j]['actions'][0]
                if a1['subject'] == a2['subject']:
                    continue
                # combine score changes
                new_scores = dict(base)
                # apply a1
                if a1['subject'] == 'TOEIC':
                    new_scores['TOEIC'] = 1
                else:
                    new_scores[a1['subject']] = float(a1['to'])
                # apply a2
                if a2['subject'] == 'TOEIC':
                    new_scores['TOEIC'] = 1
                else:
                    new_scores[a2['subject']] = float(a2['to'])

                actions = [dict(a1), dict(a2)]
                # normalize step cost
                actions[0]['steps'] = int(a1.get('steps', 1))
                actions[1]['steps'] = int(a2.get('steps', 1))
                add_candidate(actions, new_scores)

        reaching2 = [c for c in candidates if c['reaches_target']]
        if reaching2:
            reaching2.sort(key=lambda c: (c['cost_steps'], c['subjects_changed'], -c['prob_target_after']))
            best = reaching2[0]
        else:
            # fallback: best progress
            candidates.sort(key=lambda c: (-c['rank_gain'], -(c['prob_target_after'] - base_prob_target), c['cost_steps']))
            best = candidates[0] if candidates else None

    suggestions = []
    if best:
        for action in best['actions']:
            subj = action['subject']
            if subj == 'TOEIC':
                suggestions.append({
                    'subject': 'TOEIC',
                    'current_score': int(toeic_val) if toeic_val is not None else 0,
                    'target_score': 1,
                    'reason': f"Đạt TOEIC giúp tăng khả năng đạt mục tiêu '{target}'." if best['reaches_target'] else f"Đạt TOEIC giúp cải thiện gần mục tiêu '{target}'.",
                    'importance': min(0.1, max(0.02, abs(best['prob_target_after'] - best['prob_target_before']) * 0.1)),
                })
            else:
                cur = action.get('from')
                to = action.get('to')
                suggestions.append({
                    'subject': subj,
                    'current_score': float(cur) if cur is not None else None,
                    'target_score': float(to) if to is not None else None,
                    'reason': f"Tăng điểm để chuyển nhãn sang '{target}'." if best['reaches_target'] else f"Tăng điểm để cải thiện gần mục tiêu '{target}'.",
                    'importance': min(0.1, max(0.02, abs(best['prob_target_after'] - best['prob_target_before']) * 0.1)),
                })

    # Add missing important subjects as 'gợi ý bổ sung'
    missing = _important_subjects_missing(input_scores)
    for subject in missing:
        if any(s.get('subject') == subject for s in suggestions):
            continue
        suggestions.append({
            'subject': subject,
            'reason': 'Bổ sung điểm môn này để hệ thống đánh giá chính xác và hoàn thiện điều kiện tốt nghiệp.',
            'importance': 0.02,
        })

    # If no suggestions found (very rare), fallback to lowest-score subjects
    if not suggestions:
        scores_only = [(k, v) for k, v in (input_scores or {}).items() if k != 'TOEIC' and isinstance(v, (int, float))]
        scores_only.sort(key=lambda kv: kv[1])
        for subject, val in scores_only[:3]:
            suggestions.append({
                'subject': subject,
                'current_score': float(val),
                'target_score': float(min(4.0, float(val) + 0.5)),
                'reason': f"Ưu tiên cải thiện môn này để tiến gần mục tiêu '{target}'.",
                'importance': 0.03,
            })

    return target, suggestions

def _prediction_label_rank(lbl: str):
    if not lbl:
        return None
    s = str(lbl).lower()
    # Order (worst -> best): đình chỉ, vượt quá do không hoàn thành môn học, vượt quá do thiếu toeic,
    # tốt nghiệp trung bình, tốt nghiệp khá, tốt nghiệp giỏi
    if 'đình' in s or 'dinh' in s:
        return 0
    if 'không hoàn thành' in s or 'khong hoan thanh' in s or 'không hoàn thành môn' in s or 'khong hoan thanh mon' in s:
        return 1
    if 'toeic' in s and ('không' in s or 'khong' in s or 'thiếu' in s or 'thieu' in s):
        return 2
    if 'trung bình' in s or 'trung binh' in s:
        return 3
    if 'khá' in s or 'kha' in s:
        return 4
    if 'giỏi' in s or 'gioi' in s:
        return 5
    # fallback heuristics
    if 'vượt quá' in s and 'không' in s:
        return 1
    if 'vượt quá' in s and 'toeic' in s:
        return 2
    return 3


def _prediction_best_label_and_prob(probabilities: dict):
    if not isinstance(probabilities, dict) or not probabilities:
        return '', 0.0
    best_label = ''
    best_prob = -1.0
    for k, v in probabilities.items():
        try:
            vv = float(v)
        except Exception:
            vv = -1.0
        if vv > best_prob:
            best_prob = vv
            best_label = k
    return best_label or '', float(best_prob if best_prob >= 0 else 0.0)


def _format_added_subjects(subs):
    try:
        subs = sorted(list(subs))
    except Exception:
        subs = []
    if not subs:
        return ''
    return ', '.join(subs)


def _is_delay_risk_label(label_lower: str) -> bool:
    s = (label_lower or '').strip().lower()
    if not s:
        return False

    # Negative outcomes (delay / not graduating on time)
    if 'vượt quá' in s or 'vuot qua' in s:
        return True
    if 'đình chỉ' in s or 'dinh chi' in s:
        return True
    if 'không hoàn thành' in s or 'khong hoan thanh' in s:
        return True
    # TOEIC missing / not met
    if 'toeic' in s and ('thiếu' in s or 'thieu' in s or 'không' in s or 'khong' in s):
        return True

    return False


def _compute_delay_risk(probabilities: dict):
    """Compute 'risk of delayed graduation' as sum of probabilities for negative outcome labels.

    Returns:
        float in [0,1] or None when probabilities is invalid.
    """
    if not isinstance(probabilities, dict) or not probabilities:
        return None
    risk = 0.0
    seen_any = False
    for label, prob in probabilities.items():
        try:
            p = float(prob)
        except Exception:
            continue
        if p < 0:
            continue
        seen_any = True
        try:
            s = str(label).lower()
        except Exception:
            s = ''
        if _is_delay_risk_label(s):
            risk += p
    if not seen_any:
        return None
    if risk < 0.0:
        risk = 0.0
    if risk > 1.0:
        risk = 1.0
    return float(risk)


def _compute_prediction_notice(new_input: dict, new_probs: dict, old_input: dict, old_probs: dict):
    """Compute the same notice message as in /history for (new vs previous) prediction."""
    try:
        new_inputs = set(k for k in (new_input or {}).keys() if not str(k).startswith('_')) if isinstance(new_input, dict) else set()
        old_inputs = set(k for k in (old_input or {}).keys() if not str(k).startswith('_')) if isinstance(old_input, dict) else set()
        added_subjects = new_inputs - old_inputs
        added_list = _format_added_subjects(added_subjects)

        # Preferred: show 3-case notice based on change in "delay risk" percentage.
        try:
            new_risk = _compute_delay_risk(new_probs)
            old_risk = _compute_delay_risk(old_probs)
        except Exception:
            new_risk, old_risk = None, None
        if new_risk is not None and old_risk is not None:
            prev_pct = round(float(old_risk) * 100.0, 1)
            curr_pct = round(float(new_risk) * 100.0, 1)
            delta_pct = round(curr_pct - prev_pct, 1)  # percentage-points

            eps = 0.05
            if delta_pct > eps:
                title = _('Cảnh báo học tập!')
                desc = _('Nguy cơ trễ tốt nghiệp của bạn đã tăng so với lần dự đoán trước. Bạn nên xem chi tiết để có kế hoạch điều chỉnh phù hợp.')
                if added_list:
                    desc = _('Nguy cơ trễ tốt nghiệp của bạn đã tăng so với lần dự đoán trước (thêm môn: {added_list}). Bạn nên xem chi tiết để có kế hoạch điều chỉnh phù hợp.').format(
                        added_list=added_list
                    )
                return {
                    'type': 'warning',
                    'title': title,
                    'description': desc,
                    'message': desc,
                    'prev_risk_pct': prev_pct,
                    'curr_risk_pct': curr_pct,
                    'delta_risk_pct': delta_pct,
                }
            if delta_pct < -eps:
                title = _('Bạn đã tiến bộ hơn!')
                desc = _('Nguy cơ trễ tốt nghiệp của bạn đã giảm so với lần dự đoán trước. Bạn nên xem chi tiết để có kế hoạch điều chỉnh phù hợp.')
                if added_list:
                    desc = _('Nguy cơ trễ tốt nghiệp của bạn đã giảm so với lần dự đoán trước (thêm môn: {added_list}). Bạn nên xem chi tiết để có kế hoạch điều chỉnh phù hợp.').format(
                        added_list=added_list
                    )
                return {
                    'type': 'congrats',
                    'title': title,
                    'description': desc,
                    'message': desc,
                    'prev_risk_pct': prev_pct,
                    'curr_risk_pct': curr_pct,
                    'delta_risk_pct': delta_pct,
                }

            title = _('Kết quả ổn định')
            desc = _('Nguy cơ trễ tốt nghiệp của bạn không thay đổi so với lần dự đoán trước. Bạn nên xem chi tiết để có kế hoạch điều chỉnh phù hợp.')
            if added_list:
                desc = _('Nguy cơ trễ tốt nghiệp của bạn không thay đổi so với lần dự đoán trước (thêm môn: {added_list}). Bạn nên xem chi tiết để có kế hoạch điều chỉnh phù hợp.').format(
                    added_list=added_list
                )
            return {
                'type': 'neutral',
                'title': title,
                'description': desc,
                'message': desc,
                'prev_risk_pct': prev_pct,
                'curr_risk_pct': curr_pct,
                'delta_risk_pct': delta_pct,
            }

        new_label, new_prob = _prediction_best_label_and_prob(new_probs)
        old_label, old_prob = _prediction_best_label_and_prob(old_probs)
        nr = _prediction_label_rank(new_label)
        orr = _prediction_label_rank(old_label)

        if nr is not None and orr is not None:
            if int(nr) < int(orr):
                msg = (
                    _('Cảnh báo: Kết quả dự đoán lần này thấp hơn lần trước (thêm môn: {added_list}). Hãy cố gắng cải thiện nhé.').format(
                        added_list=added_list
                    )
                    if added_list else
                    _('Cảnh báo: Kết quả dự đoán lần này thấp hơn lần trước. Hãy cố gắng cải thiện nhé.')
                )
                return {'type': 'warning', 'message': msg}
            if int(nr) > int(orr):
                msg = (
                    _('Chúc mừng! Kết quả dự đoán lần này tốt hơn lần trước (thêm môn: {added_list}). Giữ vững và tiếp tục phát huy.').format(
                        added_list=added_list
                    )
                    if added_list else
                    _('Chúc mừng! Kết quả dự đoán lần này tốt hơn lần trước. Giữ vững và tiếp tục phát huy.')
                )
                return {'type': 'congrats', 'message': msg}
            return {'type': 'neutral', 'message': _('Kết quả dự đoán lần này bằng lần trước. Hãy cố gắng cải thiện nhé.')}

        # Fallback to confidence comparison
        try:
            if float(new_prob) < float(old_prob):
                drop = (float(old_prob) - float(new_prob)) * 100.0
                drop_s = f"{round(drop, 1)}%"
                msg = (
                    _('Cảnh báo: Kết quả lần này tệ hơn lần trước ({drop_s} giảm độ tin cậy) sau khi thêm môn: {added_list}. Hãy xem xét ôn tập để cải thiện.').format(
                        drop_s=drop_s, added_list=added_list
                    )
                    if added_list else
                    _('Cảnh báo: Kết quả lần này tệ hơn lần trước ({drop_s} giảm độ tin cậy). Hãy xem xét ôn tập để cải thiện.').format(
                        drop_s=drop_s
                    )
                )
                return {'type': 'warning', 'message': msg}
            if float(new_prob) > float(old_prob):
                inc = (float(new_prob) - float(old_prob)) * 100.0
                inc_s = f"{round(inc, 1)}%"
                msg = (
                    _('Chúc mừng! Kết quả lần này tốt hơn lần trước ({inc_s} tăng độ tin cậy) sau khi thêm môn: {added_list}.').format(
                        inc_s=inc_s, added_list=added_list
                    )
                    if added_list else
                    _('Chúc mừng! Kết quả lần này tốt hơn lần trước ({inc_s} tăng độ tin cậy).').format(
                        inc_s=inc_s
                    )
                )
                return {'type': 'congrats', 'message': msg}
            return {'type': 'neutral', 'message': _('Kết quả dự đoán lần này bằng lần trước. Hãy cố gắng cải thiện nhé.')}
        except Exception:
            return None
    except Exception:
        return None


def _get_latest_prediction_notice_for_student(mssv: str):
    """Return notice dict {type,message} based on latest 2 saved predictions for this student."""
    mssv = (mssv or '').strip()
    if not mssv:
        return None
    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT input_data, prediction_result FROM prediction_history WHERE mssv = %s ORDER BY id DESC LIMIT 2',
            (mssv,),
        )
        rows = cursor.fetchall() or []
    finally:
        try:
            conn.close()
        except Exception:
            pass

    if len(rows) < 2:
        return None

    import json as _json
    new_input_raw, new_pred_raw = rows[0]
    old_input_raw, old_pred_raw = rows[1]
    try:
        new_input = _json.loads(new_input_raw) if isinstance(new_input_raw, str) else (new_input_raw or {})
    except Exception:
        new_input = {}
    try:
        old_input = _json.loads(old_input_raw) if isinstance(old_input_raw, str) else (old_input_raw or {})
    except Exception:
        old_input = {}
    try:
        new_probs = _json.loads(new_pred_raw) if isinstance(new_pred_raw, str) else (new_pred_raw or {})
    except Exception:
        new_probs = {}
    try:
        old_probs = _json.loads(old_pred_raw) if isinstance(old_pred_raw, str) else (old_pred_raw or {})
    except Exception:
        old_probs = {}

    return _compute_prediction_notice(new_input, new_probs, old_input, old_probs)

@app.route('/')
def index():
    # Keep the prediction UI accessible to teacher/admin as well.
    # Admin can still navigate to admin pages via /admin/*.
    return render_template('index.html', subjects=predictor.subject_columns)


@app.route('/dashboard')
def dashboard_page():
    """Backward-compatible alias for dashboard.

    The dashboard now lives at /history. Keep /dashboard as a redirect so older links still work.
    """
    return redirect('/history')


@app.route('/admin')
def admin_home():
    guard = _admin_guard_redirect()
    if guard:
        return guard
    # Keep admin landing consistent with staff home.
    return redirect('/')


@app.route('/admin/users', methods=['GET', 'POST'])
def admin_users():
    """Trang admin: quản lý users (thêm/xóa/sửa)."""
    guard = _admin_guard_redirect()
    if guard:
        return guard

    # Pagination
    try:
        page = int(request.args.get('page', '1'))
    except Exception:
        page = 1
    role_filter = (request.args.get('role') or '').strip().lower()
    if role_filter not in ['', 'student', 'teacher', 'admin']:
        role_filter = ''

    q = (request.args.get('q') or '').strip()
    page_size = 10
    if page < 1:
        page = 1

    msg = None
    error = None

    if request.method == 'POST':
        action = (request.form.get('action') or '').strip()

        if action == 'create':
            username = (request.form.get('username') or '').strip()
            password = (request.form.get('password') or '').strip()
            role = (request.form.get('role') or 'student').strip() or 'student'
            student_ho_dem = (request.form.get('student_ho_dem') or '').strip()
            student_ten = (request.form.get('student_ten') or '').strip()
            lop = (request.form.get('lop') or '').strip()
            nganh = (request.form.get('nganh') or '').strip()

            staff_ho_dem = (request.form.get('staff_ho_dem') or '').strip()
            staff_ten = (request.form.get('staff_ten') or '').strip()
            staff_email = (request.form.get('staff_email') or '').strip()
            staff_phone = (request.form.get('staff_phone') or '').strip()
            homeroom_classes = request.form.getlist('homeroom_classes')

            try:
                # If creating a student, class must be selected from DB (classes table) when available.
                role_lower = str(role).lower()
                if role_lower == 'student':
                    if not lop:
                        raise ValueError(_('Vui lòng chọn lớp cho sinh viên.'))
                    class_exists = _mysql_class_exists_in_table(lop)
                    if class_exists is False:
                        raise ValueError(_('Lớp đã chọn không tồn tại trong danh sách. Vui lòng tạo lớp mới bằng nút [+].'))

                if role_lower in ['teacher', 'admin']:
                    if not staff_ho_dem or not staff_ten:
                        raise ValueError(_('Vui lòng nhập Họ đệm và Tên cho giảng viên/admin.'))

                _mysql_create_user(username=username, password=password, role=role)
                if role_lower == 'student':
                    _mysql_ensure_student_scores_row(
                        mssv=username,
                        ho_dem=student_ho_dem or None,
                        ten=student_ten or None,
                        lop=lop or None,
                        nganh=nganh or None,
                    )
                elif role_lower in ['teacher', 'admin']:
                    homeroom_json = None
                    try:
                        if role_lower == 'teacher':
                            homeroom_json = json.dumps([str(x).strip() for x in (homeroom_classes or []) if str(x).strip()])
                    except Exception:
                        homeroom_json = None
                    _mysql_upsert_teacher_profile(
                        username=username,
                        ho_dem=staff_ho_dem or None,
                        ten=staff_ten or None,
                        email=staff_email or None,
                        phone=staff_phone or None,
                        homeroom_classes=homeroom_json,
                    )
                msg = _('Đã tạo user thành công.')
            except Exception as e:
                error = str(e)

        elif action == 'import_bulk':
            try:
                upload = request.files.get('users_file')
                if not upload or not getattr(upload, 'filename', None):
                    raise ValueError(_('Vui lòng chọn file CSV để import.'))

                import io

                raw = upload.read() or b''
                if not raw:
                    raise ValueError(_('File CSV trống.'))

                text = None
                for enc in ('utf-8-sig', 'utf-8', 'latin-1'):
                    try:
                        text = raw.decode(enc)
                        break
                    except Exception:
                        continue
                if text is None:
                    raise ValueError(_('Không đọc được file CSV (encoding không hợp lệ).'))

                sample = text[:4096]
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=',;\t|')
                except Exception:
                    dialect = csv.excel

                def _norm(s: str) -> str:
                    s = (s or '').strip().lower()
                    s = s.replace('\ufeff', '')
                    return s

                def _get(row: dict, *keys: str) -> str:
                    for k in keys:
                        v = row.get(k)
                        if v is None:
                            continue
                        v = str(v).strip()
                        if v != '':
                            return v
                    return ''

                def _norm_role(v: str) -> str:
                    s = (v or '').strip().lower()
                    s = s.replace('_', ' ').replace('-', ' ').strip()
                    if s in ('student', 'sv', 'sinh vien', 'sinhvien'):
                        return 'student'
                    if s in ('teacher', 'gv', 'giang vien', 'giangvien'):
                        return 'teacher'
                    if s in ('admin',):
                        return 'admin'
                    return 'student'

                reader = csv.DictReader(io.StringIO(text), dialect=dialect)
                if not reader.fieldnames:
                    raise ValueError(_('File CSV không có header.'))

                # Normalize header keys so Vietnamese/English variations work.
                keymap: dict[str, str] = {}
                for fn in reader.fieldnames:
                    n = _norm(fn)
                    if n in ('username', 'user', 'tai khoan', 'tài khoản', 'taikhoan', 'account', 'mssv'):
                        keymap[fn] = 'username'
                    elif n in ('password', 'mat khau', 'mật khẩu', 'matkhau', 'pass'):
                        keymap[fn] = 'password'
                    elif n in ('role', 'quyen', 'quyền'):
                        keymap[fn] = 'role'
                    elif n in ('ho dem', 'họ đệm', 'hodem', 'ho_dem', 'first name', 'firstname', 'familyname'):
                        keymap[fn] = 'ho_dem'
                    elif n in ('ten', 'tên', 'name', 'last name', 'lastname', 'givenname'):
                        keymap[fn] = 'ten'
                    elif n in ('lop', 'lớp', 'class', 'class_name'):
                        keymap[fn] = 'lop'
                    elif n in ('nganh', 'ngành', 'major'):
                        keymap[fn] = 'nganh'
                    elif n in ('email',):
                        keymap[fn] = 'email'
                    elif n in ('phone', 'sdt', 'sđt', 'so dt', 'số dt', 'so dien thoai', 'số điện thoại'):
                        keymap[fn] = 'phone'
                    elif n in ('homeroom_classes', 'chu nhiem lop', 'chủ nhiệm lớp', 'chunhiemlop'):
                        keymap[fn] = 'homeroom_classes'
                    else:
                        keymap[fn] = n

                created = 0
                skipped = 0
                failed = 0
                errors: list[str] = []

                row_idx = 1
                for raw_row in reader:
                    row_idx += 1
                    row = {keymap.get(k, _norm(k)): (v if v is not None else '') for k, v in (raw_row or {}).items()}
                    try:
                        username = _get(row, 'username')
                        if not username:
                            raise ValueError(_('Thiếu tài khoản (username/MSSV).'))

                        password = _get(row, 'password')
                        if not password:
                            password = '1'

                        role = _norm_role(_get(row, 'role'))

                        ho_dem = _get(row, 'student_ho_dem', 'staff_ho_dem', 'ho_dem')
                        ten = _get(row, 'student_ten', 'staff_ten', 'ten')
                        lop = _get(row, 'lop')
                        nganh = _get(row, 'nganh')
                        staff_email = _get(row, 'email')
                        staff_phone = _get(row, 'phone')
                        homeroom_raw = _get(row, 'homeroom_classes')

                        if role == 'student':
                            if not lop:
                                raise ValueError(_('Vui lòng chọn lớp cho sinh viên.'))
                            class_exists = _mysql_class_exists_in_table(lop)
                            if class_exists is False:
                                # Auto-create missing class for bulk import.
                                try:
                                    _mysql_create_class(lop)
                                except Exception:
                                    raise ValueError(_('Không tạo được lớp.'))
                            elif class_exists is None:
                                # `classes` table missing: best-effort create it.
                                try:
                                    _mysql_create_class(lop)
                                except Exception:
                                    pass
                        elif role in ['teacher', 'admin']:
                            if not ho_dem or not ten:
                                raise ValueError(_('Vui lòng nhập Họ đệm và Tên cho giảng viên/admin.'))

                        _mysql_create_user(username=username, password=password, role=role)

                        if role == 'student':
                            _mysql_ensure_student_scores_row(
                                mssv=username,
                                ho_dem=ho_dem or None,
                                ten=ten or None,
                                lop=lop or None,
                                nganh=nganh or None,
                            )
                        elif role in ['teacher', 'admin']:
                            homeroom_json = None
                            try:
                                if role == 'teacher':
                                    parts = [p.strip() for p in (homeroom_raw or '').replace(',', ';').split(';') if p.strip()]
                                    homeroom_json = json.dumps(parts)
                            except Exception:
                                homeroom_json = None
                            _mysql_upsert_teacher_profile(
                                username=username,
                                ho_dem=ho_dem or None,
                                ten=ten or None,
                                email=staff_email or None,
                                phone=staff_phone or None,
                                homeroom_classes=homeroom_json,
                            )

                        created += 1
                    except Exception as e:
                        msg_e = str(e)
                        if 'Tài khoản đã tồn tại' in msg_e or 'tồn tại' in msg_e.lower():
                            skipped += 1
                        else:
                            failed += 1
                            if len(errors) < 10:
                                errors.append(_('Dòng %(row)d: %(error)s', row=row_idx, error=msg_e))

                msg = _('Import users: đã tạo %(created)d, bỏ qua %(skipped)d, lỗi %(failed)d.', created=created, skipped=skipped, failed=failed)
                if errors:
                    error = '\n'.join(errors)
            except Exception as e:
                error = str(e)

        elif action == 'delete':
            try:
                user_id = int(request.form.get('user_id') or '0')
            except Exception:
                user_id = 0

            try:
                # Không cho xóa chính mình để tránh tự khóa admin.
                me = str(session.get('mssv') or '')
                target = _mysql_get_user_by_id(user_id)
                if not target:
                    raise ValueError(_('Không tìm thấy user để xóa'))
                if str(target.get('username') or '') == me:
                    raise ValueError(_('Không thể xóa chính tài khoản đang đăng nhập'))

                deleted = _mysql_delete_user(user_id)
                # Nếu là sinh viên thì xóa luôn dòng điểm để tránh rác dữ liệu.
                try:
                    if deleted and str(deleted.get('role') or '').strip().lower() == 'student':
                        conn = _get_mysql_connection()
                        try:
                            cur = conn.cursor()
                            cur.execute('DELETE FROM sinhvien_scores WHERE MSSV=%s', (str(deleted.get('username') or '').strip(),))
                            conn.commit()
                        finally:
                            try:
                                conn.close()
                            except Exception:
                                pass
                except Exception:
                    pass

                # Nếu là teacher/admin thì xóa teacher_profiles để tránh rác dữ liệu.
                try:
                    if deleted and str(deleted.get('role') or '').strip().lower() in ['teacher', 'admin']:
                        _mysql_delete_teacher_profile(str(deleted.get('username') or '').strip())
                except Exception:
                    pass

                msg = _('Đã xóa user.')
            except Exception as e:
                error = str(e)

        elif action == 'reset_pw_1':
            try:
                user_id = int(request.form.get('user_id') or '0')
            except Exception:
                user_id = 0

            try:
                me = str(session.get('mssv') or '')
                target = _mysql_get_user_by_id(user_id)
                if not target:
                    raise ValueError(_('Không tìm thấy user để reset mật khẩu'))
                if str(target.get('username') or '') == me:
                    raise ValueError(_('Không thể reset mật khẩu của chính tài khoản đang đăng nhập'))

                conn = _get_mysql_connection()
                try:
                    cur = conn.cursor()
                    cur.execute(
                        'UPDATE users SET password = %s WHERE id = %s',
                        (generate_password_hash('1'), int(user_id)),
                    )
                    conn.commit()
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass

                msg = _("Đã reset mật khẩu user '%(username)s' về 1.", username=str(target.get('username') or ''))
            except Exception as e:
                error = str(e)

        else:
            error = _('Thao tác không hợp lệ.')

    total_users = _mysql_count_users(role=role_filter or None, username_query=q or None)
    total_pages = max(1, (total_users + page_size - 1) // page_size)
    if page > total_pages:
        page = total_pages
    offset = (page - 1) * page_size
    users = _mysql_list_users(limit=page_size, offset=offset, role=role_filter or None, username_query=q or None)

    # Provide class list for student creation dropdown.
    classes = _mysql_list_classes_from_table()
    if classes is None:
        # Fallback: derive from sinhvien_scores if `classes` table doesn't exist.
        try:
            conn = _get_mysql_connection()
            try:
                cur = conn.cursor()
                cur.execute('SELECT DISTINCT Lop FROM sinhvien_scores WHERE Lop IS NOT NULL AND Lop != "" ORDER BY Lop')
                rows = cur.fetchall() or []
                classes = [str(r[0]) for r in rows if r and r[0] is not None and str(r[0]).strip() != '']
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        except Exception:
            classes = []
    return render_template(
        'admin_users.html',
        admin=session.get('mssv'),
        users=users,
        classes=classes or [],
        role_filter=role_filter,
        q=q,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        total_users=total_users,
        msg=msg,
        error=error,
    )


@app.route('/admin/users/sample_csv', methods=['GET'])
def admin_users_sample_csv():
    """Download sample CSV for bulk importing users."""
    guard = _admin_guard_redirect()
    if guard:
        return guard

    import io

    sample_text = (
        'username,password,role,ho_dem,ten,lop,nganh,email,phone,homeroom_classes\n'
        '21001234,Abc@1234,student,Nguyễn Văn,An,DHHTTT16A,Hệ thống Thông tin,,,\n'
        '21005678,Abc@1234,student,Trần Thị,Bình,DHHTTT17A,Hệ thống Thông tin,,,\n'
        'gv001,Abc@1234,teacher,Lê Minh,Khôi,,,gv001@domain.com,0901234567,"DHHTTT16A;DHHTTT17A"\n'
        'gv002,Abc@1234,teacher,Phạm Thu,Hà,,,gv002@domain.com,0902345678,"DHHTTT18A"\n'
        'admin01,Abc@1234,admin,Nguyễn Thị,Admin,,,admin01@domain.com,0909999999,\n'
    )

    mem = io.BytesIO()
    mem.write(sample_text.encode('utf-8-sig'))
    mem.seek(0)
    return send_file(
        mem,
        as_attachment=True,
        download_name='sample_import_users.csv',
        mimetype='text/csv',
    )


@app.route('/admin/users/<int:user_id>/edit', methods=['GET', 'POST'])
def admin_user_edit(user_id: int):
    guard = _admin_guard_redirect()
    if guard:
        return guard

    user = _mysql_get_user_by_id(user_id)
    if not user:
        return redirect('/admin/users')

    msg = None
    error = None

    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        role = (request.form.get('role') or '').strip()
        new_password = request.form.get('new_password')
        student_ho_dem = (request.form.get('student_ho_dem') or '').strip()
        student_ten = (request.form.get('student_ten') or '').strip()
        staff_ho_dem = (request.form.get('staff_ho_dem') or '').strip()
        staff_ten = (request.form.get('staff_ten') or '').strip()
        staff_email = (request.form.get('staff_email') or '').strip()
        staff_phone = (request.form.get('staff_phone') or '').strip()
        homeroom_classes = request.form.getlist('homeroom_classes')

        try:
            old_username = str(user.get('username') or '')
            old_role = str(user.get('role') or '').strip().lower()
            new_role = str(role or '').strip().lower()

            if new_role in ['teacher', 'admin']:
                if not staff_ho_dem or not staff_ten:
                    raise ValueError(_('Vui lòng nhập Họ đệm và Tên cho giảng viên/admin.'))

            _mysql_update_user(user_id, username=username, role=role, new_password=new_password)

            # Đồng bộ sinhvien_scores cho student.
            if new_role == 'student':
                # Nếu đổi MSSV, chuyển dữ liệu điểm sang MSSV mới (nếu có).
                if old_username and old_username != username:
                    conn = _get_mysql_connection()
                    try:
                        cur = conn.cursor()
                        cur.execute('SELECT COUNT(*) FROM sinhvien_scores WHERE MSSV=%s', (old_username,))
                        old_exists = (cur.fetchone() or [0])[0] > 0
                        if old_exists:
                            cur.execute('UPDATE sinhvien_scores SET MSSV=%s WHERE MSSV=%s', (username, old_username))
                            conn.commit()
                    finally:
                        try:
                            conn.close()
                        except Exception:
                            pass

                _mysql_ensure_student_scores_row(mssv=username, ho_dem=student_ho_dem or None, ten=student_ten or None)

                # Nếu đổi từ teacher/admin sang student thì xóa teacher_profiles (tránh rác dữ liệu).
                if old_role in ['teacher', 'admin']:
                    try:
                        _mysql_delete_teacher_profile(username)
                    except Exception:
                        pass

            elif new_role in ['teacher', 'admin']:
                # Nếu đổi username, migrate teacher profile.
                if old_username and old_username != username:
                    try:
                        _mysql_migrate_teacher_profile_username(old_username, username)
                    except Exception:
                        pass
                homeroom_json = None
                try:
                    if new_role == 'teacher':
                        homeroom_json = json.dumps([str(x).strip() for x in (homeroom_classes or []) if str(x).strip()])
                except Exception:
                    homeroom_json = None
                _mysql_upsert_teacher_profile(
                    username=username,
                    ho_dem=staff_ho_dem or None,
                    ten=staff_ten or None,
                    email=staff_email or None,
                    phone=staff_phone or None,
                    homeroom_classes=homeroom_json,
                )

                # Nếu đổi role từ student sang teacher/admin, có thể giữ sinhvien_scores để không mất dữ liệu.
                # (Không xóa ở đây.)

            else:
                # Role lạ: không làm gì thêm.
                pass

            msg = _('Đã cập nhật user.')
            user = _mysql_get_user_by_id(user_id)
        except Exception as e:
            error = str(e)

    # Lấy thông tin họ/tên từ sinhvien_scores nếu có.
    student_ho_dem_val = ''
    student_ten_val = ''
    staff_ho_dem_val = ''
    staff_ten_val = ''
    staff_email_val = ''
    staff_phone_val = ''
    staff_homeroom_classes = []
    try:
        if str(user.get('role') or '').strip().lower() == 'student':
            row = _mysql_get_student_scores_row(str(user.get('username') or '').strip())
            if row:
                student_ho_dem_val = (row.get('Ho_dem') or '')
                student_ten_val = (row.get('Ten') or '')
        elif str(user.get('role') or '').strip().lower() in ['teacher', 'admin']:
            prof = _mysql_get_teacher_profile(str(user.get('username') or '').strip())
            if prof:
                staff_ho_dem_val = (prof.get('ho_dem') or prof.get('Ho_dem') or '')
                staff_ten_val = (prof.get('ten') or prof.get('Ten') or '')
                staff_email_val = (prof.get('email') or '')
                staff_phone_val = (prof.get('phone') or '')
                raw_hc = prof.get('homeroom_classes')
                if raw_hc:
                    try:
                        if isinstance(raw_hc, (list, tuple)):
                            staff_homeroom_classes = [str(x) for x in raw_hc]
                        else:
                            staff_homeroom_classes = [str(x) for x in (json.loads(raw_hc) or [])]
                    except Exception:
                        staff_homeroom_classes = []
    except Exception:
        pass

    # Provide class list for homeroom selection.
    classes = _mysql_list_classes_from_table()
    if classes is None:
        try:
            conn = _get_mysql_connection()
            try:
                cur = conn.cursor()
                cur.execute('SELECT DISTINCT Lop FROM sinhvien_scores WHERE Lop IS NOT NULL AND Lop != "" ORDER BY Lop')
                rows = cur.fetchall() or []
                classes = [str(r[0]) for r in rows if r and r[0] is not None and str(r[0]).strip() != '']
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        except Exception:
            classes = []

    return render_template(
        'admin_user_edit.html',
        admin=session.get('mssv'),
        user=user,
        student_ho_dem=student_ho_dem_val,
        student_ten=student_ten_val,
        staff_ho_dem=staff_ho_dem_val,
        staff_ten=staff_ten_val,
        staff_email=staff_email_val,
        staff_phone=staff_phone_val,
        classes=classes or [],
        staff_homeroom_classes=staff_homeroom_classes or [],
        msg=msg,
        error=error,
    )


@app.route('/admin/homeroom', methods=['GET', 'POST'])
def admin_homeroom_classes():
    """Admin page: search teacher by username and update homeroom classes."""
    guard = _admin_guard_redirect()
    if guard:
        return guard

    msg = None
    error = None
    teacher_username = (request.values.get('username') or '').strip()
    teacher_user = None
    teacher_profile = None
    selected_classes: list[str] = []
    show_editor = False

    # Load classes list
    classes = _mysql_list_classes_from_table()
    if classes is None:
        try:
            conn = _get_mysql_connection()
            try:
                cur = conn.cursor()
                cur.execute('SELECT DISTINCT Lop FROM sinhvien_scores WHERE Lop IS NOT NULL AND Lop != "" ORDER BY Lop')
                rows = cur.fetchall() or []
                classes = [str(r[0]) for r in rows if r and r[0] is not None and str(r[0]).strip() != '']
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        except Exception:
            classes = []

    if request.method == 'POST':
        action = (request.form.get('action') or '').strip().lower() or 'search'
        teacher_username = (request.form.get('username') or '').strip()

        try:
            if not teacher_username:
                raise ValueError(_('Vui lòng nhập username giảng viên.'))

            teacher_user = _mysql_get_user_by_username(teacher_username)
            if not teacher_user:
                raise ValueError(_('Không tìm thấy user theo username này.'))
            if str(teacher_user.get('role') or '').strip().lower() != 'teacher':
                raise ValueError(_('User này không phải giảng viên (role != teacher).'))

            if action == 'search':
                prof = _mysql_get_teacher_profile(teacher_username) or {}
                teacher_profile = prof
                selected_classes = _parse_homeroom_classes(prof.get('homeroom_classes'))
                show_editor = True

            elif action in ['save', 'update']:
                homeroom_classes = request.form.getlist('homeroom_classes')
                normalized = [str(x).strip() for x in (homeroom_classes or []) if str(x).strip()]
                homeroom_json = json.dumps(normalized, ensure_ascii=False)

                prof = _mysql_get_teacher_profile(teacher_username) or {}
                _mysql_upsert_teacher_profile(
                    username=teacher_username,
                    ho_dem=(prof.get('ho_dem') or prof.get('Ho_dem') or None),
                    ten=(prof.get('ten') or prof.get('Ten') or None),
                    email=(prof.get('email') or None),
                    phone=(prof.get('phone') or None),
                    homeroom_classes=homeroom_json,
                )
                msg = _('Đã cập nhật lớp chủ nhiệm.')
                selected_classes = normalized
                teacher_profile = _mysql_get_teacher_profile(teacher_username) or prof
                show_editor = True
            else:
                raise ValueError(_('Thao tác không hợp lệ.'))

        except Exception as e:
            error = str(e)
            show_editor = False

    elif teacher_username:
        # Allow direct open with ?username=... to prefill and show editor.
        teacher_user = _mysql_get_user_by_username(teacher_username)
        if teacher_user and str(teacher_user.get('role') or '').strip().lower() == 'teacher':
            prof = _mysql_get_teacher_profile(teacher_username) or {}
            teacher_profile = prof
            selected_classes = _parse_homeroom_classes(prof.get('homeroom_classes'))
            show_editor = True

    # Build display info for template (best-effort)
    teacher_info = None
    if teacher_user and str(teacher_user.get('role') or '').strip().lower() == 'teacher':
        prof = teacher_profile or _mysql_get_teacher_profile(teacher_username) or {}
        ho_dem_val = (prof.get('ho_dem') or prof.get('Ho_dem') or '').strip()
        ten_val = (prof.get('ten') or prof.get('Ten') or '').strip()
        fullname = (ho_dem_val + ' ' + ten_val).strip() or (_mysql_get_teacher_fullname(teacher_username) or '')
        teacher_info = {
            'username': teacher_username,
            'fullname': fullname,
            'email': (prof.get('email') or '').strip(),
            'phone': (prof.get('phone') or '').strip(),
        }

    return render_template(
        'admin_homeroom.html',
        admin=session.get('mssv'),
        msg=msg,
        error=error,
        username=teacher_username,
        show_editor=show_editor,
        teacher_info=teacher_info,
        selected_classes=selected_classes or [],
        classes=classes or [],
    )


@app.route('/admin/homeroom/manage', methods=['GET', 'POST'])
def admin_homeroom_manage():
    """Admin page: manage homeroom assignments (list + clear + go to update)."""
    guard = _admin_guard_redirect()
    if guard:
        return guard

    msg = None
    error = None
    q = (request.values.get('q') or '').strip()

    if request.method == 'POST':
        action = (request.form.get('action') or '').strip().lower()
        username = (request.form.get('username') or '').strip()
        try:
            if action != 'clear':
                raise ValueError(_('Thao tác không hợp lệ.'))
            if not username:
                raise ValueError(_('Thiếu username giảng viên.'))

            teacher_user = _mysql_get_user_by_username(username)
            if not teacher_user:
                raise ValueError(_('Không tìm thấy user theo username này.'))
            if str(teacher_user.get('role') or '').strip().lower() != 'teacher':
                raise ValueError(_('User này không phải giảng viên (role != teacher).'))

            prof = _mysql_get_teacher_profile(username) or {}
            _mysql_upsert_teacher_profile(
                username=username,
                ho_dem=(prof.get('ho_dem') or prof.get('Ho_dem') or None),
                ten=(prof.get('ten') or prof.get('Ten') or None),
                email=(prof.get('email') or None),
                phone=(prof.get('phone') or None),
                homeroom_classes=None,
            )
            msg = _('Đã xoá gán lớp chủ nhiệm.')
        except Exception as e:
            error = str(e)

    teachers = _mysql_list_teachers_with_homeroom(username_query=q or None, limit=500, offset=0)

    return render_template(
        'admin_homeroom_manage.html',
        admin=session.get('mssv'),
        msg=msg,
        error=error,
        q=q,
        teachers=teachers or [],
    )


@app.route('/admin/scores', methods=['GET', 'POST'])
def admin_scores():
    """Trang admin: nhập/cập nhật điểm cho MSSV vào MySQL (XAMPP)."""
    guard = _admin_guard_redirect()
    if guard:
        return guard

    subjects = list(getattr(predictor, 'subject_columns', []) or [])
    valid_scores_by_subject = {}
    for s in subjects:
        try:
            valid_scores_by_subject[s] = predictor.get_valid_scores(s)
        except Exception:
            valid_scores_by_subject[s] = []

    mssv = (request.values.get('mssv') or '').strip()
    lookup_attempted = bool(mssv) and request.method == 'GET'

    # Only allow working with students that exist in `users` (role=student).
    user_row = _mysql_get_user_by_username(mssv) if mssv else None
    user_role = (user_row.get('role') if user_row else '')
    user_is_student = bool(user_row) and str(user_role).strip().lower() == 'student'

    existing = _mysql_get_student_scores_row(mssv) if (mssv and user_is_student) else None
    personal_info = None
    if mssv and user_is_student:
        try:
            ho_dem_val = (existing.get('Ho_dem') if existing else '') or ''
            ten_val = (existing.get('Ten') if existing else '') or ''
            full_name = f"{ho_dem_val} {ten_val}".strip()
            lop_val = (existing.get('Lop') if (existing and 'Lop' in existing) else '') or ''
            nganh_val = (existing.get('Nganh') if (existing and 'Nganh' in existing) else '') or ''

            nam_val = (existing.get('Nam') if (existing and 'Nam' in existing) else '') or ''
            if not nam_val:
                mssv_str = str(mssv)
                if len(mssv_str) >= 2:
                    dau_so = mssv_str[:2]
                    if dau_so == '19':
                        nam_val = _('Năm 6')
                    elif dau_so == '20':
                        nam_val = _('Năm 5')
                    elif dau_so == '21':
                        nam_val = _('Năm 4')
                    elif dau_so == '22':
                        nam_val = _('Năm 3')
                    elif dau_so == '23':
                        nam_val = _('Năm 2')
                    elif dau_so == '24':
                        nam_val = _('Năm 1')

            personal_info = {
                'mssv': mssv,
                'ho_dem': ho_dem_val,
                'ten': ten_val,
                'full_name': full_name,
                'lop': lop_val,
                'nganh': nganh_val,
                'nam': nam_val,
            }
        except Exception:
            personal_info = {'mssv': mssv, 'ho_dem': '', 'ten': '', 'full_name': '', 'lop': '', 'nganh': '', 'nam': ''}
    msg = None
    error = None

    if request.method == 'POST':
        action = (request.form.get('action') or '').strip()

        if action == 'import_scores_bulk':
            try:
                upload = request.files.get('scores_file')
                if not upload or not getattr(upload, 'filename', None):
                    raise ValueError(_('Vui lòng chọn file CSV để import.'))

                import io

                raw_bytes = upload.read() or b''
                if not raw_bytes:
                    raise ValueError(_('File CSV trống.'))

                text = None
                for enc in ('utf-8-sig', 'utf-8', 'latin-1'):
                    try:
                        text = raw_bytes.decode(enc)
                        break
                    except Exception:
                        continue
                if text is None:
                    raise ValueError(_('Không đọc được file CSV (encoding không hợp lệ).'))

                sample = text[:4096]
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=',;\t|')
                except Exception:
                    dialect = csv.excel

                def _norm(s: str) -> str:
                    s = (s or '').strip().lower().replace('\ufeff', '')
                    return s

                def _get(row: dict, *keys: str) -> str:
                    for k in keys:
                        v = row.get(k)
                        if v is None:
                            continue
                        v = str(v).strip()
                        if v != '':
                            return v
                    return ''

                reader = csv.DictReader(io.StringIO(text), dialect=dialect)
                if not reader.fieldnames:
                    raise ValueError(_('File CSV không có header.'))

                # Normalize header keys. Keep exact subject column names as targets.
                subject_map: dict[str, str] = {}
                for s in subjects:
                    subject_map[_norm(s)] = s

                keymap: dict[str, str] = {}
                for fn in reader.fieldnames:
                    n = _norm(fn)
                    if n in ('mssv', 'username', 'user', 'tai khoan', 'tài khoản', 'taikhoan', 'account'):
                        keymap[fn] = 'mssv'
                    elif n in ('ho dem', 'họ đệm', 'hodem', 'ho_dem'):
                        keymap[fn] = 'ho_dem'
                    elif n in ('ten', 'tên', 'name'):
                        keymap[fn] = 'ten'
                    elif n in ('lop', 'lớp', 'class', 'class_name'):
                        keymap[fn] = 'lop'
                    elif n in ('nganh', 'ngành', 'major'):
                        keymap[fn] = 'nganh'
                    elif n in ('password', 'mat khau', 'mật khẩu', 'matkhau', 'pass'):
                        keymap[fn] = 'password'
                    elif n in subject_map:
                        keymap[fn] = subject_map[n]
                    else:
                        keymap[fn] = n

                processed = 0
                created_users = 0
                updated_scores = 0
                failed = 0
                errors: list[str] = []

                row_idx = 1
                for raw_row in reader:
                    row_idx += 1
                    row = {keymap.get(k, _norm(k)): (v if v is not None else '') for k, v in (raw_row or {}).items()}
                    try:
                        mssv_row = _get(row, 'mssv')
                        if not mssv_row:
                            raise ValueError(_('Thiếu MSSV.'))

                        ho_dem_row = _get(row, 'ho_dem')
                        ten_row = _get(row, 'ten')
                        lop_row = _get(row, 'lop')
                        nganh_row = _get(row, 'nganh')

                        # Ensure class exists (best-effort) when provided.
                        if lop_row:
                            try:
                                _mysql_create_class(lop_row)
                            except Exception:
                                pass

                        # Ensure student user exists (create if missing).
                        user_row = _mysql_get_user_by_username(mssv_row)
                        if not user_row:
                            pw = _get(row, 'password') or '1'
                            _mysql_create_user(username=mssv_row, password=pw, role='student')
                            created_users += 1
                        else:
                            role_val = str(user_row.get('role') or '').strip().lower()
                            if role_val != 'student':
                                raise ValueError(_('MSSV đã tồn tại nhưng role không phải student.'))

                        # Ensure row exists and update personal columns.
                        _mysql_ensure_student_scores_row(
                            mssv=mssv_row,
                            ho_dem=ho_dem_row or None,
                            ten=ten_row or None,
                            lop=lop_row or None,
                            nganh=nganh_row or None,
                        )

                        updates = {}
                        for s in subjects:
                            if s not in row:
                                continue
                            raw_val = str(row.get(s) or '').strip()
                            if raw_val == '':
                                continue
                            try:
                                if s == 'TOEIC':
                                    updates[s] = 1 if raw_val.lower() in ['1', 'true', 'đạt', 'dat', 'pass'] else 0
                                else:
                                    val_f = float(raw_val)
                                    try:
                                        if hasattr(predictor, 'validate_score') and not predictor.validate_score(s, val_f):
                                            continue
                                    except Exception:
                                        pass
                                    updates[s] = val_f
                            except Exception:
                                continue

                        db_action = _mysql_upsert_student_scores(mssv=mssv_row, ho_dem=None, ten=None, score_updates=updates)
                        if db_action in ('insert', 'update'):
                            updated_scores += 1
                        processed += 1
                    except Exception as e:
                        failed += 1
                        if len(errors) < 10:
                            errors.append(_('Dòng %(row)d: %(error)s', row=row_idx, error=str(e)))

                msg = _('Import điểm: xử lý %(processed)d, tạo %(created)d user, cập nhật %(updated)d dòng, lỗi %(failed)d.',
                        processed=processed, created=created_users, updated=updated_scores, failed=failed)
                if errors:
                    error = '\n'.join(errors)
            except Exception as e:
                error = str(e)

        else:
            # Default: update a single student scores from the form.
            # Re-check student existence in `users`.
            user_row = _mysql_get_user_by_username(mssv) if mssv else None
            user_role = (user_row.get('role') if user_row else '')
            user_is_student = bool(user_row) and str(user_role).strip().lower() == 'student'
            if not user_is_student:
                error = _('MSSV không tồn tại trong bảng users (role=student). Không thể nhập điểm.')
                return render_template(
                    'admin_scores.html',
                    admin=session.get('mssv'),
                    mssv=mssv,
                    existing=None,
                    personal_info=None,
                    user_is_student=False,
                    lookup_attempted=True,
                    subjects=subjects,
                    valid_scores_by_subject=valid_scores_by_subject,
                    msg=None,
                    error=error,
                )

            ho_dem = (request.form.get('ho_dem') or '').strip() or None
            ten = (request.form.get('ten') or '').strip() or None

            updates = {}
            for s in subjects:
                raw = request.form.get(s)
                if raw is None:
                    continue
                raw = str(raw).strip()
                if raw == '':
                    continue
                try:
                    if s == 'TOEIC':
                        updates[s] = 1 if raw in ['1', 'true', 'True', 'đạt', 'dat', 'pass'] else 0
                    else:
                        updates[s] = float(raw)
                except Exception:
                    continue

            try:
                db_action = _mysql_upsert_student_scores(mssv=mssv, ho_dem=ho_dem, ten=ten, score_updates=updates)
                existing = _mysql_get_student_scores_row(mssv)
                if db_action == 'insert':
                    msg = _('Đã tạo dòng điểm cho sinh viên và lưu lên MySQL.')
                elif db_action == 'update':
                    msg = _('Đã cập nhật điểm lên MySQL.')
                else:
                    msg = _('Không có thay đổi để lưu.')
            except Exception as e:
                error = _('Lỗi lưu điểm: %(error)s', error=str(e))

    return render_template(
        'admin_scores.html',
        admin=session.get('mssv'),
        mssv=mssv,
        existing=existing,
        personal_info=personal_info,
        user_is_student=user_is_student,
        lookup_attempted=lookup_attempted,
        subjects=subjects,
        valid_scores_by_subject=valid_scores_by_subject,
        msg=msg,
        error=error,
    )


@app.route('/admin/batch', methods=['GET'])
def admin_batch():
    """Legacy admin batch page.

    Product change: remove the old Admin-only batch UI and reuse the staff (teacher) batch
    flow on the main prediction page.
    """
    guard = _admin_guard_redirect()
    if guard:
        return guard

    return redirect('/')


@app.route('/admin/scores/sample_csv', methods=['GET'])
def admin_scores_sample_csv():
    """Download sample CSV for bulk importing scores."""
    guard = _admin_guard_redirect()
    if guard:
        return guard

    import io

    subjects = list(getattr(predictor, 'subject_columns', []) or [])
    header = ['MSSV', 'Ho_dem', 'Ten', 'Lop', 'Nganh'] + subjects
    rows = []
    # Minimal sample rows; users will replace MSSV and scores.
    rows.append(['21001234', 'Nguyễn Văn', 'An', 'DHHTTT16A', 'Hệ thống Thông tin'] + ['' for _ in subjects])
    rows.append(['21005678', 'Trần Thị', 'Bình', 'DHHTTT17A', 'Hệ thống Thông tin'] + ['' for _ in subjects])

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(header)
    for r in rows:
        writer.writerow(r)

    mem = io.BytesIO()
    mem.write(out.getvalue().encode('utf-8-sig'))
    mem.seek(0)
    return send_file(
        mem,
        as_attachment=True,
        download_name='sample_import_scores.csv',
        mimetype='text/csv',
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        input_scores = {}
        # Chỉ lấy các môn mà người dùng thực sự nhập điểm
        for subject in predictor.subject_columns:
            score_str = data.get(subject, '')
            if score_str and str(score_str).strip():
                try:
                    if subject == 'TOEIC':
                        if str(score_str).lower() in ['đạt', 'dat', '1', 'pass']:
                            input_scores[subject] = 1
                        elif str(score_str).lower() in ['không đạt', 'khong dat', '0', 'fail']:
                            input_scores[subject] = 0
                    else:
                        score = float(score_str)
                        if predictor.validate_score(subject, score):
                            input_scores[subject] = score
                except ValueError:
                    pass

        if not input_scores:
            return jsonify({'error': _('Vui lòng nhập ít nhất một điểm môn học hợp lệ. Lưu ý: KLTN chỉ nhận điểm từ 1.5-4.0.')})




        # Thực hiện dự đoán bằng XGBoost
        xgb_pred, xgb_probs, _, _ = _xgb_predict_for_response(input_scores)

        # Map prediction to graduation_status, graduation_type, is_graduated
        graduation_status = str(xgb_pred)
        # Suy luận các trường còn lại dựa trên graduation_status
        graduation_type = ''
        is_graduated = False
        s = graduation_status.lower()
        if 'giỏi' in s or 'gioi' in s:
            graduation_type = 'Giỏi'
            is_graduated = True
        elif 'khá' in s or 'kha' in s:
            graduation_type = 'Khá'
            is_graduated = True
        elif 'trung bình' in s or 'trung binh' in s:
            graduation_type = 'Trung bình'
            is_graduated = True
        elif 'đình chỉ' in s or 'dinh chi' in s:
            graduation_type = 'Đình chỉ'
            is_graduated = False
        elif 'không hoàn thành' in s or 'khong hoan thanh' in s:
            graduation_type = 'Không hoàn thành'
            is_graduated = False
        elif 'toeic' in s and ('không' in s or 'khong' in s or 'thiếu' in s or 'thieu' in s):
            graduation_type = 'Thiếu TOEIC'
            is_graduated = False
        else:
            graduation_type = graduation_status
            is_graduated = False

        toeic_comparison = _compute_toeic_comparison(input_scores)

        response = {
            'input_scores': input_scores,
            'xgb_prediction': xgb_pred,
            'xgb_probabilities': xgb_probs,
            'graduation_status': graduation_status,
            'graduation_type': graduation_type,
            'is_graduated': is_graduated,
            # So sánh kịch bản có TOEIC (đạt) vs không có TOEIC
            'toeic_comparison': toeic_comparison
        }

        # Gợi ý cải thiện (lật nhãn / nâng bậc) theo bước +0.5
        target_level, suggestions = _build_future_attention_suggestions(input_scores, graduation_status, xgb_probs)
        response['target_level'] = target_level
        response['future_attention_suggestions'] = suggestions

        # Lưu lịch sử dự đoán vào MySQL (chỉ lưu kết quả XGBoost)
        from flask import session
        mssv = session.get('mssv')
        if mssv:
            history_id = save_prediction_history(
                mssv=mssv,
                input_data=input_scores,
                prediction_result={
                    'xgb_prediction': xgb_pred,
                    'xgb_probabilities': xgb_probs,
                    'graduation_status': graduation_status,
                    'graduation_type': graduation_type,
                    'is_graduated': is_graduated
                },
                prediction_with_toeic=toeic_comparison,
                analysis_result=None,
                analysis_summary=graduation_status
            )

            # Expose current history id for "Xem chi tiết".
            response['history_id'] = history_id

            # Build the same notice as on /history and include it for immediate UI feedback.
            try:
                response['notice'] = _get_latest_prediction_notice_for_student(mssv)
                if isinstance(response.get('notice'), dict) and history_id is not None:
                    response['notice']['history_id'] = history_id
            except Exception:
                response['notice'] = None

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': _('Lỗi xử lý: %(error)s', error=str(e))})

@app.route('/get_subjects')
def get_subjects():
    return jsonify({'subjects': predictor.subject_columns})


@app.route('/api/classes', methods=['GET', 'POST'])
def get_classes():
    """GET: list classes from `classes` table (preferred). POST: create a new class (admin only)."""
    if request.method == 'POST':
        if _session_role_lower() != 'admin':
            return jsonify({'error': 'Forbidden'}), 403
        payload = request.get_json(silent=True) or {}
        class_name = (payload.get('class_name') or payload.get('lop') or '').strip()
        try:
            created = _mysql_create_class(class_name)
            classes = _mysql_list_classes_from_table() or []
            return jsonify({'ok': True, 'created': created, 'classes': classes})
        except Exception as e:
            return jsonify({'ok': False, 'error': str(e)}), 400

    # GET
    try:
        classes = _mysql_list_classes_from_table()
        if classes is None:
            # Fallback to sinhvien_scores.Lop
            conn = _get_mysql_connection()
            try:
                cursor = conn.cursor()
                cursor.execute('SELECT DISTINCT Lop FROM sinhvien_scores WHERE Lop IS NOT NULL AND Lop != "" ORDER BY Lop')
                rows = cursor.fetchall() or []
                classes = [r[0] for r in rows]
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        role = _session_role_lower()
        if role == 'teacher':
            allowed = set(_teacher_allowed_classes())
            classes = [c for c in (classes or []) if c in allowed]
        elif role == 'admin':
            classes = classes or []
        else:
            # Do not expose class lists to anonymous/non-staff.
            classes = []

        return jsonify({'classes': classes or []})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/class/<lop>/students')
def get_students_by_class(lop):
    """Trả về danh sách sinh viên (MSSV, Ho_dem, Ten) cho một lớp cụ thể"""
    try:
        role = _session_role_lower()
        if role == 'teacher':
            allowed = set(_teacher_allowed_classes())
            if str(lop) not in allowed:
                return jsonify({'error': 'Forbidden'}), 403
        elif role != 'admin':
            return jsonify({'error': 'Forbidden'}), 403

        conn = _get_mysql_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('SELECT MSSV, Ho_dem, Ten FROM sinhvien_scores WHERE Lop = %s', (lop,))
            rows = cursor.fetchall()
        finally:
            try:
                conn.close()
            except Exception:
                pass
        students = []
        for r in rows:
            students.append({'mssv': r[0], 'ho_dem': r[1], 'ten': r[2]})
        return jsonify({'students': students})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/batch_predict_students', methods=['POST'])
def batch_predict_students():
    """Endpoint thực hiện dự đoán hàng loạt cho danh sách MSSV (hoặc cho một lớp).
    Nhận JSON: {"mssv_list": [...]} hoặc {"lop": "DHHTTT17A"}
    Trả về kết quả tương tự `/batch_predict` nhưng lấy dữ liệu từ DB.
    """
    try:
        # Staff-only: teacher/admin
        role = _session_role_lower()
        if role not in ['teacher', 'admin']:
            return jsonify({'error': 'Forbidden'}), 403

        data = request.json or {}
        mssv_list = data.get('mssv_list')
        lop = data.get('lop')

        # Teacher authorization: only allow actions within assigned homeroom classes.
        role = _session_role_lower()
        teacher_allowed: set[str] | None = None
        if role == 'teacher':
            teacher_allowed = set(_teacher_allowed_classes())
            if not teacher_allowed:
                return jsonify({'error': _('Bạn chưa được phân công lớp chủ nhiệm')}), 403

        # Nếu cung cấp lớp, lấy toàn bộ MSSV trong lớp
        if not mssv_list and lop:
            if teacher_allowed is not None and str(lop) not in teacher_allowed:
                return jsonify({'error': 'Forbidden'}), 403
            conn = _get_mysql_connection()
            try:
                cursor = conn.cursor()
                cursor.execute('SELECT MSSV FROM sinhvien_scores WHERE Lop = %s', (lop,))
                rows = cursor.fetchall()
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            mssv_list = [r[0] for r in rows]

        # If teacher supplies explicit MSSV list, filter to only those in allowed classes.
        if teacher_allowed is not None and mssv_list:
            cleaned = [str(x).strip() for x in (mssv_list or []) if str(x).strip()]
            if cleaned:
                conn = _get_mysql_connection()
                try:
                    cursor = conn.cursor()
                    placeholders = ','.join(['%s'] * len(cleaned))
                    cursor.execute(f'SELECT MSSV, Lop FROM sinhvien_scores WHERE MSSV IN ({placeholders})', tuple(cleaned))
                    rows = cursor.fetchall() or []
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
                allowed_mssv = {str(r[0]) for r in rows if str(r[1]) in teacher_allowed}
                mssv_list = [m for m in cleaned if m in allowed_mssv]
            else:
                mssv_list = []

            if not mssv_list:
                return jsonify({'error': 'Forbidden'}), 403

        if not mssv_list:
            return jsonify({'error': _('Không có MSSV để dự đoán')}), 400

        results = []
        for mssv in mssv_list:
            try:
                student_data = get_student_by_mssv(mssv)
                if not student_data:
                    results.append({'mssv': mssv, 'error': _('Không tìm thấy sinh viên')})
                    continue

                # Chuẩn hoá input_scores giống như trong batch_predict
                input_scores = {}
                for subject, score in student_data['scores'].items():
                    if score is not None and score != '':
                        try:
                            if subject == 'TOEIC':
                                if str(score).lower() in ['đạt', 'dat', '1', 'pass', 'true']:
                                    input_scores[subject] = 1
                                elif str(score).lower() in ['không đạt', 'khong dat', '0', 'fail', 'false']:
                                    input_scores[subject] = 0
                            else:
                                score_float = float(score)
                                if predictor.validate_score(subject, score_float):
                                    input_scores[subject] = score_float
                        except (ValueError, TypeError):
                            continue

                if not input_scores:
                    results.append({'mssv': mssv, 'student_info': student_data['personal_info'], 'error': _('Không có điểm hợp lệ để dự đoán')})
                    continue

                xgb_pred, xgb_probs = predictor.predict(input_scores)
                if hasattr(xgb_pred, 'item'):
                    xgb_pred = xgb_pred.item()
                xgb_probs = {k: float(v) for k, v in xgb_probs.items()}

                delay_risk = _compute_delay_risk(xgb_probs)
                risk_pct = round(float(delay_risk or 0.0) * 100.0, 1)
                risk_level = _risk_level_from_pct(risk_pct)
                reason_breakdown = _reason_breakdown_from_probs(xgb_probs)
                graduation_status = str(xgb_pred)
                graduation_type = ''
                is_graduated = False
                s = graduation_status.lower()
                if 'giỏi' in s or 'gioi' in s:
                    graduation_type = 'Giỏi'
                    is_graduated = True
                elif 'khá' in s or 'kha' in s:
                    graduation_type = 'Khá'
                    is_graduated = True
                elif 'trung bình' in s or 'trung binh' in s:
                    graduation_type = 'Trung bình'
                    is_graduated = True
                elif 'đình chỉ' in s or 'dinh chi' in s:
                    graduation_type = 'Đình chỉ'
                    is_graduated = False
                elif 'không hoàn thành' in s or 'khong hoan thanh' in s:
                    graduation_type = 'Không hoàn thành'
                    is_graduated = False
                elif 'toeic' in s and ('không' in s or 'khong' in s or 'thiếu' in s or 'thieu' in s):
                    graduation_type = 'Thiếu TOEIC'
                    is_graduated = False
                else:
                    graduation_type = graduation_status
                    is_graduated = False

                rec = {
                    'mssv': mssv,
                    'student_info': _normalize_student_info_for_batch(student_data.get('personal_info') or {}, str(mssv)),
                    'input_scores': input_scores,
                    'graduation_status': graduation_status,
                    'graduation_type': graduation_type,
                    'is_graduated': is_graduated,
                    'xgb_probabilities': xgb_probs,
                    'risk_pct': risk_pct,
                    'risk_level': risk_level,
                    'reason_breakdown': reason_breakdown,
                }

                # Lưu lịch sử nếu giảng viên/admin đang đăng nhập (session)
                try:
                    from flask import session
                    saver = session.get('mssv')
                    if saver:
                        toeic_comparison = _compute_toeic_comparison(input_scores)
                        input_for_save = dict(input_scores)
                        input_for_save['_student_id'] = mssv
                        try:
                            save_prediction_history(
                                mssv=saver,
                                input_data=input_for_save,
                                prediction_result={
                                    'xgb_prediction': xgb_pred,
                                    'xgb_probabilities': xgb_probs
                                },
                                prediction_with_toeic=toeic_comparison,
                                analysis_result={
                                    'graduation_status': graduation_status,
                                    'graduation_type': graduation_type,
                                    'is_graduated': is_graduated
                                },
                                analysis_summary=graduation_status
                            )
                            rec['saved'] = True
                        except Exception as e:
                            rec['saved'] = False
                            rec['save_error'] = str(e)
                except Exception:
                    rec['saved'] = False

                results.append(rec)
            except Exception as e:
                results.append({'mssv': mssv, 'error': _('Lỗi xử lý: %(error)s', error=str(e))})

        # Persist results for dashboard view
        batch_id = _new_batch_id()
        payload_for_store = {
            'batch_id': batch_id,
            'created_at': int(time.time()),
            'source': 'db',
            'requested_lop': str(lop) if lop else '',
            'requested_by': str(session.get('mssv') or ''),
            'requested_role': _session_role_lower(),
            'total': int(len(mssv_list)),
            'results': results,
        }
        try:
            _save_batch_payload(batch_id, payload_for_store)
        except Exception:
            # If persistence fails, still return raw results.
            batch_id = ''

        return jsonify({'success': True, 'batch_id': batch_id, 'total': len(mssv_list), 'results': results})

    except Exception as e:
        return jsonify({'error': _('Lỗi server: %(error)s', error=str(e))}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Endpoint cho dự đoán hàng loạt từ file upload"""
    try:
        # Staff-only: teacher/admin
        role = _session_role_lower()
        if role not in ['teacher', 'admin']:
            return jsonify({'error': 'Forbidden'}), 403

        # Kiểm tra file trong request
        if 'file' not in request.files:
            return jsonify({'error': _('Không tìm thấy file trong request')})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': _('Không có file được chọn')})
            
        if not allowed_file(file.filename):
            return jsonify({'error': _('File phải có định dạng CSV, XLS hoặc XLSX')})
        
        # Đọc file
        try:
            if file.filename.endswith('.csv'):
                df = pd.read_csv(file)
            else:  # xlsx hoặc xls
                df = pd.read_excel(file)
        except Exception as e:
            return jsonify({'error': _('Lỗi đọc file: %(error)s', error=str(e))})
        
        # Kiểm tra các cột cần thiết
        missing_subjects = []
        for subject in predictor.subject_columns:
            if subject not in df.columns:
                missing_subjects.append(subject)
        
        if missing_subjects:
            return jsonify({
                'error': _('File thiếu các cột: %(cols)s', cols=", ".join(missing_subjects)),
                'required_columns': predictor.subject_columns
            })
        
        # Thực hiện dự đoán cho từng hàng
        results = []
        for index, row in df.iterrows():
            try:
                # Xử lý điểm đầu vào cho từng sinh viên
                input_scores = {}
                student_info = {}
                
                # Lấy thông tin sinh viên (nếu có)
                if 'Họ tên' in df.columns:
                    student_info['name'] = row.get('Họ tên', _('Sinh viên %(n)s', n=index + 1))
                else:
                    student_info['name'] = _('Sinh viên %(n)s', n=index + 1)
                
                if 'MSSV' in df.columns:
                    student_info['student_id'] = row.get('MSSV', '')

                # Lấy thông tin lớp nếu file có cột lớp
                if 'Lớp' in df.columns:
                    student_info['lop'] = row.get('Lớp', '')
                elif 'Lop' in df.columns:
                    student_info['lop'] = row.get('Lop', '')
                
                # Xử lý điểm các môn học
                for subject in predictor.subject_columns:
                    if pd.notna(row[subject]) and str(row[subject]).strip():
                        try:
                            if subject == 'TOEIC':
                                # Xử lý TOEIC
                                toeic_value = str(row[subject]).lower().strip()
                                if toeic_value in ['đạt', 'dat', '1', 'pass', 'true']:
                                    input_scores[subject] = 1
                                elif toeic_value in ['không đạt', 'khong dat', '0', 'fail', 'false']:
                                    input_scores[subject] = 0
                            else:
                                # Các môn học thông thường
                                score = float(row[subject])
                                if predictor.validate_score(subject, score):
                                    input_scores[subject] = score
                        except (ValueError, TypeError):
                            continue
                
                # Thực hiện dự đoán nếu có ít nhất một điểm
                if input_scores:
                    xgb_pred, xgb_probs = predictor.predict(input_scores)
                    if hasattr(xgb_pred, 'item'):
                        xgb_pred = xgb_pred.item()
                    xgb_probs = {k: float(v) for k, v in xgb_probs.items()}

                    delay_risk = _compute_delay_risk(xgb_probs)
                    risk_pct = round(float(delay_risk or 0.0) * 100.0, 1)
                    risk_level = _risk_level_from_pct(risk_pct)
                    reason_breakdown = _reason_breakdown_from_probs(xgb_probs)
                    graduation_status = str(xgb_pred)
                    graduation_type = ''
                    is_graduated = False
                    s = graduation_status.lower()
                    if 'giỏi' in s or 'gioi' in s:
                        graduation_type = 'Giỏi'
                        is_graduated = True
                    elif 'khá' in s or 'kha' in s:
                        graduation_type = 'Khá'
                        is_graduated = True
                    elif 'trung bình' in s or 'trung binh' in s:
                        graduation_type = 'Trung bình'
                        is_graduated = True
                    elif 'đình chỉ' in s or 'dinh chi' in s:
                        graduation_type = 'Đình chỉ'
                        is_graduated = False
                    elif 'không hoàn thành' in s or 'khong hoan thanh' in s:
                        graduation_type = 'Không hoàn thành'
                        is_graduated = False
                    elif 'toeic' in s and ('không' in s or 'khong' in s or 'thiếu' in s or 'thieu' in s):
                        graduation_type = 'Thiếu TOEIC'
                        is_graduated = False
                    else:
                        graduation_type = graduation_status
                        is_graduated = False

                    rec = {
                        'row_index': index + 1,
                        'student_info': _normalize_student_info_for_batch(student_info, str(student_info.get('student_id') or '')),
                        'input_scores': input_scores,
                        'graduation_status': graduation_status,
                        'graduation_type': graduation_type,
                        'is_graduated': is_graduated,
                        'xgb_probabilities': xgb_probs,
                        'risk_pct': risk_pct,
                        'risk_level': risk_level,
                        'reason_breakdown': reason_breakdown,
                    }

                    # Attempt to save history for this row if user is logged in (session)
                    try:
                        from flask import session
                        mssv = session.get('mssv')
                        if mssv:
                            toeic_comparison = _compute_toeic_comparison(input_scores)

                            # include student id in input_data when available
                            input_for_save = dict(input_scores)
                            if 'student_id' in student_info and student_info['student_id']:
                                input_for_save['_student_id'] = student_info['student_id']

                            try:
                                save_prediction_history(
                                    mssv=mssv,
                                    input_data=input_for_save,
                                    prediction_result={
                                        'xgb_prediction': xgb_pred,
                                        'xgb_probabilities': xgb_probs
                                    },
                                    prediction_with_toeic=toeic_comparison,
                                    analysis_result={
                                        'graduation_status': graduation_status,
                                        'graduation_type': graduation_type,
                                        'is_graduated': is_graduated
                                    },
                                    analysis_summary=graduation_status
                                )
                                rec['saved'] = True
                            except Exception as e:
                                # Log and continue
                                rec['saved'] = False
                                rec['save_error'] = str(e)
                    except Exception:
                        # session not available or other issue - skip saving
                        rec['saved'] = False

                    results.append(rec)
                else:
                    results.append({
                        'row_index': index + 1,
                        'student_info': student_info,
                        'error': 'Không có điểm hợp lệ để dự đoán'
                    })
                    
            except Exception as e:
                results.append({
                    'row_index': index + 1,
                    'student_info': {'name': f'Sinh viên {index + 1}'},
                    'error': f'Lỗi xử lý: {str(e)}'
                })
        
        # Persist results for dashboard view
        batch_id = _new_batch_id()
        payload_for_store = {
            'batch_id': batch_id,
            'created_at': int(time.time()),
            'source': 'file',
            'requested_by': str(session.get('mssv') or ''),
            'requested_role': _session_role_lower(),
            'total_records': int(len(df)),
            'processed_records': int(len(results)),
            'results': results,
        }
        try:
            _save_batch_payload(batch_id, payload_for_store)
        except Exception:
            batch_id = ''

        return jsonify({
            'success': True,
            'batch_id': batch_id,
            'total_records': len(df),
            'processed_records': len(results),
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': f'Lỗi xử lý file: {str(e)}'})

@app.route('/download_sample')
def download_sample():
    """Tạo và tải file mẫu CSV"""
    try:
        # Tạo DataFrame mẫu với các cột cần thiết
        sample_data = {}
        sample_data['Họ tên'] = ['Nguyễn Văn A', 'Trần Thị B', 'Lê Văn C']
        sample_data['MSSV'] = ['2021001', '2021002', '2021003']
        
        # Thêm các cột môn học với dữ liệu mẫu
        for subject in predictor.subject_columns:
            if subject == 'TOEIC':
                sample_data[subject] = ['Đạt', 'Không đạt', 'Đạt']
            else:
                sample_data[subject] = [3.5, 2.0, 4.0]
        
        df_sample = pd.DataFrame(sample_data)
        
        # Tạo file CSV trong bộ nhớ
        output = io.StringIO()
        df_sample.to_csv(output, index=False, encoding='utf-8-sig')
        output.seek(0)
        
        # Chuyển đổi thành BytesIO để có thể download
        mem = io.BytesIO()
        mem.write(output.getvalue().encode('utf-8-sig'))
        mem.seek(0)
        
        return send_file(
            mem,
            as_attachment=True,
            download_name='mau_du_lieu_du_doan.csv',
            mimetype='text/csv'
        )
        
    except Exception as e:
        return jsonify({'error': f'Lỗi tạo file mẫu: {str(e)}'})


@app.route('/batch_dashboard/<batch_id>', methods=['GET'])
def batch_dashboard(batch_id):
    """Render dashboard UI for a previously computed batch result."""
    # Staff-only UI: teacher/admin
    try:
        if not session.get('mssv'):
            return redirect('/login_teacher')
    except Exception:
        return redirect('/login_teacher')
    if _session_role_lower() not in ['teacher', 'admin']:
        return redirect('/')

    payload = _load_batch_payload(batch_id)
    if not payload:
        abort(404)

    results = payload.get('results') or []
    valid = [r for r in results if isinstance(r, dict) and not r.get('error')]

    # Pagination: fixed 5 students per page.
    page_size = 5
    try:
        page = int((request.args.get('page') or '1').strip())
    except Exception:
        page = 1
    if page < 1:
        page = 1

    # Sort by risk_pct (desc) for stable listing (exclude error rows from the table).
    sorted_results = [r for r in results if isinstance(r, dict) and not r.get('error')]
    try:
        sorted_results.sort(key=lambda x: float(x.get('risk_pct') or 0.0), reverse=True)
    except Exception:
        pass

    total_items = len(sorted_results)
    total_pages = int((total_items + page_size - 1) // page_size) if total_items > 0 else 1
    if page > total_pages:
        page = total_pages
    start = (page - 1) * page_size
    end = start + page_size
    page_results = sorted_results[start:end]

    payload_view = dict(payload)
    payload_view['results'] = page_results
    counts = {
        'high': 0,
        'risk': 0,
        'safe': 0,
        'error': 0,
    }
    for r in results:
        if not isinstance(r, dict) or r.get('error'):
            counts['error'] += 1
            continue
        lvl = (r.get('risk_level') or '').lower()
        if 'cao' in lvl:
            counts['high'] += 1
        elif 'trung' in lvl:
            counts['risk'] += 1
        else:
            counts['safe'] += 1

    # Aggregate reasons among high-risk students (or all valid if none).
    # UI expects counts (like the mockup), not sum of percentages.
    reasons_total = {
        'Thiếu môn bắt buộc': 0,
        'Chưa đạt TOEIC': 0,
        'GPA thấp': 0,
    }
    base_for_reasons = [r for r in valid if (str(r.get('risk_level') or '').lower().find('cao') >= 0)]
    if not base_for_reasons:
        base_for_reasons = valid
    for r in base_for_reasons:
        rb = r.get('reason_breakdown') or {}
        if not isinstance(rb, dict):
            continue

        def _p(k: str) -> float:
            try:
                return float(rb.get(k) or 0.0)
            except Exception:
                return 0.0

        miss_p = _p('Thiếu môn bắt buộc')
        toeic_p = _p('Chưa đạt TOEIC')
        gpa_p = _p('GPA thấp')
        best_key = max(
            [('Thiếu môn bắt buộc', miss_p), ('Chưa đạt TOEIC', toeic_p), ('GPA thấp', gpa_p)],
            key=lambda x: x[1],
        )[0]
        reasons_total[best_key] += 1

    ctx = {
        'batch_id': str(batch_id),
        'payload': payload_view,
        'counts': counts,
        'reasons_total': reasons_total,
        'page': page,
        'page_size': page_size,
        'total_pages': total_pages,
        'total_items': total_items,
    }
    return render_template('batch_dashboard.html', **ctx)


@app.route('/batch_dashboard/<batch_id>/detail/<student_id>', methods=['GET'])
def batch_detail(batch_id: str, student_id: str):
    """Detail page for a single student in a batch result."""
    # Staff-only UI: teacher/admin
    try:
        if not session.get('mssv'):
            return redirect('/login_teacher')
    except Exception:
        return redirect('/login_teacher')
    if _session_role_lower() not in ['teacher', 'admin']:
        return redirect('/')

    payload = _load_batch_payload(batch_id)
    if not payload:
        abort(404)

    # back_page is used to keep pagination state when returning.
    try:
        back_page = int((request.args.get('page') or '').strip() or '1')
    except Exception:
        back_page = 1
    if back_page < 1:
        back_page = 1

    sid = (student_id or '').strip()
    if not sid:
        abort(404)

    results = payload.get('results') or []
    found = None
    for r in results:
        if not isinstance(r, dict) or r.get('error'):
            continue
        info = r.get('student_info') or {}
        candidate = (info.get('student_id') or r.get('mssv') or '').strip()
        if candidate == sid:
            found = r
            break
    if not found:
        abort(404)

    # Build simple hints based on reason percentages.
    rb = found.get('reason_breakdown') or {}
    try:
        missP = float(rb.get('Thiếu môn bắt buộc') or 0)
    except Exception:
        missP = 0.0
    try:
        toeicP = float(rb.get('Chưa đạt TOEIC') or 0)
    except Exception:
        toeicP = 0.0
    try:
        gpaP = float(rb.get('GPA thấp') or 0)
    except Exception:
        gpaP = 0.0

    hints = []
    if toeicP >= 10:
        hints.append('Đăng ký thi TOEIC sớm nếu có thể')
    if missP >= 10:
        hints.append('Lập kế hoạch hoàn thành các môn còn thiếu')
    if gpaP >= 10:
        hints.append('Cải thiện GPA ở các học kỳ tới')
    if not hints:
        hints.append('Theo dõi tiến trình học tập và cập nhật điểm định kỳ')

    return render_template(
        'batch_detail.html',
        batch_id=str(batch_id),
        back_page=back_page,
        rec=found,
        hints=hints,
    )


@app.route('/batch_dashboard/<batch_id>/download', methods=['GET'])
def batch_dashboard_download(batch_id):
    """Download CSV for a batch result."""
    # Staff-only: teacher/admin
    try:
        if not session.get('mssv'):
            return redirect('/login_teacher')
    except Exception:
        return redirect('/login_teacher')
    if _session_role_lower() not in ['teacher', 'admin']:
        return redirect('/')

    payload = _load_batch_payload(batch_id)
    if not payload:
        abort(404)

    results = payload.get('results') or []
    # Build CSV in memory
    mem = io.BytesIO()
    text = io.TextIOWrapper(mem, encoding='utf-8-sig', newline='')
    writer = csv.writer(text)

    writer.writerow([
        'MSSV',
        'Họ tên',
        'Lớp',
        'Nguy cơ trễ (%)',
        'Mức cảnh báo',
        'Kết quả dự đoán',
        'Loại',
        'Thiếu môn (%)',
        'TOEIC (%)',
        'GPA thấp (%)',
        'Ghi chú',
    ])

    for r in results:
        if not isinstance(r, dict):
            continue
        info = r.get('student_info') or {}
        rb = r.get('reason_breakdown') or {}
        note = r.get('error') or ''
        writer.writerow([
            info.get('student_id') or r.get('mssv') or '',
            info.get('name') or '',
            info.get('lop') or '',
            r.get('risk_pct') if r.get('risk_pct') is not None else '',
            r.get('risk_level') or '',
            r.get('graduation_status') or '',
            r.get('graduation_type') or '',
            rb.get('Thiếu môn bắt buộc') if isinstance(rb, dict) else '',
            rb.get('Chưa đạt TOEIC') if isinstance(rb, dict) else '',
            rb.get('GPA thấp') if isinstance(rb, dict) else '',
            note,
        ])

    text.flush()
    try:
        text.detach()
    except Exception:
        pass
    mem.seek(0)

    filename = f"ket_qua_du_doan_hang_loat_{secure_filename(str(batch_id))}.csv"
    return send_file(
        mem,
        as_attachment=True,
        download_name=filename,
        mimetype='text/csv',
    )


@app.route('/batch_dashboard/<batch_id>/data', methods=['GET'])
def batch_dashboard_data(batch_id: str):
    """Return full batch payload for client-side export (Excel/PDF)."""
    # Staff-only: teacher/admin
    if _session_role_lower() not in ['teacher', 'admin']:
        abort(403)

    payload = _load_batch_payload(batch_id)
    if not payload:
        abort(404)
    # Keep response minimal and JSON-serializable
    return jsonify({'ok': True, 'batch_id': str(batch_id), 'payload': payload})


# Route cho trang thông tin cá nhân
@app.route('/profile')
def profile():
    return render_template('profile.html')


@app.route('/api/get_fullname/<mssv>', methods=['GET'])
def api_get_fullname(mssv):
    """Return fullname for current logged-in student.

    Used by client pages to populate display name when localStorage is missing.
    """
    current = session.get('mssv')
    role = (session.get('role') or '').strip().lower()

    if not current:
        return jsonify({'fullname': ''}), 401

    # Student: only access own fullname. Admin/teacher may query any (for reuse).
    if str(current) != str(mssv) and role not in ['admin', 'teacher']:
        return jsonify({'fullname': ''}), 403

    fullname = _mysql_get_student_fullname(mssv)
    return jsonify({'fullname': fullname or ''})


@app.route('/api/me', methods=['GET'])
def api_me():
    """Return current logged-in user's basic info (username/role/fullname).

    Auth priority:
    - valid JWT (optional)
    - else Flask session
    """
    identity = None
    try:
        from flask_jwt_extended import verify_jwt_in_request
        try:
            verify_jwt_in_request(optional=True)
            identity = get_jwt_identity()
        except Exception:
            identity = None
    except Exception:
        identity = None

    if not identity:
        identity = session.get('mssv')

    if not identity:
        return jsonify({'ok': False, 'msg': _('Vui lòng đăng nhập lại.')}), 401

    role = (session.get('role') or '').strip() or None
    if not role:
        try:
            user = _mysql_get_user_by_username(str(identity))
            role = (user.get('role') or '').strip() if user else None
        except Exception:
            role = None

    role_lower = (role or '').strip().lower()
    fullname = None
    if role_lower == 'student':
        fullname = _mysql_get_student_fullname(str(identity))
    else:
        # teacher/admin
        fullname = _mysql_get_teacher_fullname(str(identity))

    return jsonify({
        'ok': True,
        'username': str(identity),
        'role': role or '',
        'fullname': fullname or '',
    })


def _resolve_identity_optional_jwt() -> str | None:
    """Return current username from JWT if present, else session."""
    identity = None
    try:
        from flask_jwt_extended import verify_jwt_in_request
        try:
            verify_jwt_in_request(optional=True)
            identity = get_jwt_identity()
        except Exception:
            identity = None
    except Exception:
        identity = None

    if not identity:
        identity = session.get('mssv')
    return str(identity) if identity else None


def _resolve_role_for_username(username: str | None) -> str:
    role = (session.get('role') or '').strip()
    if role:
        return role
    if not username:
        return ''
    try:
        user = _mysql_get_user_by_username(str(username))
        return (user.get('role') or '').strip() if user else ''
    except Exception:
        return ''


@app.route('/api/profile/teacher', methods=['GET'])
def api_teacher_profile_get():
    """Get current teacher/admin profile from teacher_profiles."""
    username = _resolve_identity_optional_jwt()
    if not username:
        return jsonify({'ok': False, 'msg': _('Vui lòng đăng nhập lại.')}), 401

    role_lower = (_resolve_role_for_username(username) or '').strip().lower()
    if role_lower not in ['teacher', 'admin']:
        return jsonify({'ok': False, 'msg': _('Không có quyền truy cập.')}), 403

    profile = _mysql_get_teacher_profile(username) or {}
    return jsonify({
        'ok': True,
        'username': username,
        'ho_dem': (profile.get('ho_dem') or '').strip(),
        'ten': (profile.get('ten') or '').strip(),
        'email': (profile.get('email') or '').strip(),
        'phone': (profile.get('phone') or '').strip(),
    })


@app.route('/api/profile/teacher', methods=['POST'])
def api_teacher_profile_update():
    """Update current teacher/admin profile info."""
    username = _resolve_identity_optional_jwt()
    if not username:
        return jsonify({'ok': False, 'msg': _('Vui lòng đăng nhập lại.')}), 401

    role_lower = (_resolve_role_for_username(username) or '').strip().lower()
    if role_lower not in ['teacher', 'admin']:
        return jsonify({'ok': False, 'msg': _('Không có quyền cập nhật.')}), 403

    payload = request.get_json(silent=True) or {}
    if not payload:
        payload = request.form.to_dict() if request.form else {}

    ho_dem = (payload.get('ho_dem') or '').strip()
    ten = (payload.get('ten') or '').strip()
    email = (payload.get('email') or '').strip()
    phone = (payload.get('phone') or '').strip()

    # Preserve homeroom_classes (permission source) when updating basic info.
    existing = _mysql_get_teacher_profile(username) or {}
    homeroom_raw = existing.get('homeroom_classes')
    homeroom_keep = None
    if homeroom_raw is not None:
        homeroom_keep = str(homeroom_raw)

    try:
        _mysql_upsert_teacher_profile(
            username=username,
            ho_dem=ho_dem or None,
            ten=ten or None,
            email=email or None,
            phone=phone or None,
            homeroom_classes=homeroom_keep,
        )
    except Exception as e:
        return jsonify({'ok': False, 'msg': _('Lỗi lưu thông tin: %(error)s', error=str(e))}), 500

    fullname = (ho_dem + ' ' + ten).strip()
    return jsonify({'ok': True, 'fullname': fullname})


@app.route('/avatar/<username>')
def get_avatar(username):
    """Serve user avatar from uploads; fallback to ui-avatars."""
    safe_user = _safe_avatar_basename(username)
    avatar_path = _find_existing_avatar_path(safe_user)
    if avatar_path:
        return send_from_directory(_avatar_dir(), os.path.basename(avatar_path))

    # Fallback: generate avatar from name (optional) or username.
    name = (request.args.get('name') or safe_user).strip() or safe_user
    return redirect(f'https://ui-avatars.com/api/?name={urllib.parse.quote_plus(name)}')


@app.route('/api/avatar', methods=['POST'])
def upload_avatar():
    """Upload avatar.

    Supports both:
    - Web session (cookie) auth: session['mssv']
    - JWT auth (Authorization: Bearer ...)

    Rationale: in browser UI, JWT may expire while session is still valid.
    """
    identity = None
    try:
        # If JWT is present and valid, use it; if missing/expired/invalid, ignore and fallback to session.
        from flask_jwt_extended import verify_jwt_in_request
        try:
            verify_jwt_in_request(optional=True)
            identity = get_jwt_identity()
        except Exception:
            identity = None
    except Exception:
        identity = None

    if not identity:
        identity = session.get('mssv')

    if not identity:
        return jsonify({'ok': False, 'error': _('Vui lòng đăng nhập lại.')}), 401

    if 'avatar' not in request.files:
        return jsonify({'ok': False, 'error': _('Thiếu trường file avatar')}), 400
    file = request.files['avatar']
    if not file or not file.filename:
        return jsonify({'ok': False, 'error': _('Không có file được chọn')}), 400

    filename = secure_filename(file.filename)
    _, ext = os.path.splitext(filename.lower())
    if ext not in _AVATAR_ALLOWED_EXTS:
        return jsonify({'ok': False, 'error': _('Định dạng ảnh không hỗ trợ (png/jpg/jpeg/webp).')}), 400

    # Basic size guard: reject huge avatars (Form may already be capped by MAX_CONTENT_LENGTH).
    try:
        file.stream.seek(0, os.SEEK_END)
        size = int(file.stream.tell() or 0)
        file.stream.seek(0)
        if size <= 0:
            return jsonify({'ok': False, 'error': _('File rỗng.')}), 400
        if size > 2 * 1024 * 1024:
            return jsonify({'ok': False, 'error': _('Ảnh quá lớn (tối đa 2MB).')}), 400
    except Exception:
        # If stream is not seekable, skip strict size check.
        pass

    avatar_dir = _avatar_dir()
    os.makedirs(avatar_dir, exist_ok=True)

    base = _safe_avatar_basename(identity)
    # Remove previous avatars with other extensions
    for old_ext in _AVATAR_ALLOWED_EXTS:
        old_path = os.path.join(avatar_dir, base + old_ext)
        if os.path.exists(old_path) and os.path.isfile(old_path) and old_ext != ext:
            try:
                os.remove(old_path)
            except Exception:
                pass

    save_name = base + ext
    save_path = os.path.join(avatar_dir, save_name)
    try:
        file.save(save_path)
    except Exception as e:
        return jsonify({'ok': False, 'error': _('Lỗi lưu ảnh: %(error)s', error=str(e))}), 500

    v = int(time.time())
    return jsonify({
        'ok': True,
        'avatar_url': url_for('get_avatar', username=base, v=v, _external=False),
        'v': v,
    })

# Route cho sinh viên xem lịch sử dự đoán
from flask import session, redirect

@app.route('/history')
def view_history():
    # =========================
    # DASHBOARD (SV) đặt tại /history
    # =========================
    # - Yêu cầu đăng nhập bằng session
    # - UI dashboard tự fetch dữ liệu qua /api/student_dashboard
    # - history_id trên querystring dùng để highlight 1 record trong bảng dashboard
    mssv = session.get('mssv')
    if not mssv:
        return redirect('/login')
    if _session_role_lower() != 'student':
        return redirect('/')
    return render_template('dashboard.html')


@app.route('/history/<int:history_id>')
def view_history_detail(history_id: int):
    """Chi tiết 1 lần dự đoán (dùng cho nút 'Xem chi tiết' từ cảnh báo)."""
    mssv = session.get('mssv')
    if not mssv:
        return redirect('/login')

    role_lower = _session_role_lower()

    conn = _get_mysql_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT id, mssv, input_data, prediction_result, prediction_with_toeic, analysis_result, analysis_summary, timestamp '
            'FROM prediction_history WHERE id = %s LIMIT 1',
            (int(history_id),),
        )
        row = cursor.fetchone()
        if not row:
            abort(404)

        row_mssv = str(row[1] or '').strip()
        # Authorization: student can only view own; teacher only own; admin can view all.
        if role_lower == 'admin':
            pass
        elif role_lower == 'teacher':
            if row_mssv != str(mssv):
                abort(403)
        else:
            if row_mssv != str(mssv):
                abort(403)

        import json as _json
        item = {
            'id': row[0],
            'mssv': row_mssv,
            'input_data': row[2],
            'prediction_result': row[3],
            'prediction_with_toeic': row[4],
            'analysis_result': row[5],
            'analysis_summary': row[6],
            'timestamp': row[7],
        }

        # Parse JSON blobs
        try:
            item['input_data'] = _json.loads(item['input_data']) if isinstance(item['input_data'], str) else (item['input_data'] or {})
        except Exception:
            item['input_data'] = {}
        try:
            item['prediction_result'] = _json.loads(item['prediction_result']) if isinstance(item['prediction_result'], str) else (item['prediction_result'] or {})
        except Exception:
            item['prediction_result'] = {}
        try:
            item['prediction_with_toeic'] = _json.loads(item['prediction_with_toeic']) if isinstance(item['prediction_with_toeic'], str) else (item['prediction_with_toeic'] or {})
        except Exception:
            item['prediction_with_toeic'] = {}
        # analysis_result is optional JSON
        try:
            if isinstance(item.get('analysis_result'), str) and item['analysis_result'] and item['analysis_result'].strip().startswith(('{', '[')):
                item['analysis_result'] = _json.loads(item['analysis_result'])
        except Exception:
            pass

        # Fetch previous record for the same user to show comparison.
        prev_row = None
        try:
            cursor.execute(
                'SELECT id, input_data, prediction_result, timestamp FROM prediction_history '
                'WHERE mssv = %s AND id < %s ORDER BY id DESC LIMIT 1',
                (row_mssv, int(history_id)),
            )
            prev_row = cursor.fetchone()
        except Exception:
            prev_row = None

        notice = None
        prev_item = None
        if prev_row:
            prev_item = {
                'id': prev_row[0],
                'input_data': prev_row[1],
                'prediction_result': prev_row[2],
                'timestamp': prev_row[3],
            }
            try:
                prev_item['input_data'] = _json.loads(prev_item['input_data']) if isinstance(prev_item['input_data'], str) else (prev_item['input_data'] or {})
            except Exception:
                prev_item['input_data'] = {}
            try:
                prev_item['prediction_result'] = _json.loads(prev_item['prediction_result']) if isinstance(prev_item['prediction_result'], str) else (prev_item['prediction_result'] or {})
            except Exception:
                prev_item['prediction_result'] = {}

            try:
                notice = _compute_prediction_notice(
                    item.get('input_data') or {},
                    item.get('prediction_result') or {},
                    prev_item.get('input_data') or {},
                    prev_item.get('prediction_result') or {},
                )
            except Exception:
                notice = None

        return render_template('history_detail.html', item=item, prev_item=prev_item, notice=notice)
    finally:
        try:
            conn.close()
        except Exception:
            pass


@app.route('/history_teacher')
def view_history_teacher():
    # Feature removed per product requirements.
    abort(404)


@app.route('/logout')
def logout():
    """Đăng xuất (xóa session) và điều hướng về trang đăng nhập phù hợp."""
    try:
        role_lower = str(session.get('role') or '').strip().lower()
    except Exception:
        role_lower = ''

    try:
        session.clear()
    except Exception:
        pass

    if role_lower == 'student':
        return redirect('/login')
    return redirect('/login_teacher')


if __name__ == '__main__':
    debug = (os.getenv('FLASK_DEBUG', '0').strip() == '1')
    host = os.getenv('FLASK_HOST', '0.0.0.0')
    try:
        port = int(os.getenv('PORT', '5000'))
    except Exception:
        port = 5000
    app.run(debug=debug, host=host, port=port)
