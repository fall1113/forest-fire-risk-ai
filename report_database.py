"""Supabase REST access, isolated per Streamlit session (no shared auth state).

Use only a Supabase publishable/anon key with Postgres RLS. Never embed
service_role/secret key in a public Streamlit project.
"""
from __future__ import annotations

import time
from urllib.parse import quote
from uuid import uuid4

import requests
import streamlit as st


class DatabaseUnavailable(Exception):
    pass


def configured():
    try:
        cfg = st.secrets.get('supabase', {})
        return bool(str(cfg.get('url', '')).strip() and str(cfg.get('anon_key', '')).strip())
    except Exception:
        return False


def _settings():
    if not configured():
        raise DatabaseUnavailable('Supabase belum dikonfigurasi. Baca PANDUAN_V8.md.')
    cfg = st.secrets['supabase']
    url = str(cfg['url']).rstrip('/')
    key = str(cfg['anon_key'])
    if not url.startswith('https://'):
        raise DatabaseUnavailable('URL Supabase wajib menggunakan HTTPS.')
    return url, key


def _auth():
    return st.session_state.get('sb_auth') or {}


def authenticated():
    return bool(configured() and _auth().get('access_token'))


def _headers(token=None, extra=None):
    _, key = _settings()
    h = {'apikey': key}
    # New sb_publishable_ keys are not JWTs: use them ONLY as apikey.
    # Signed-in requests always use the user's access JWT.
    if token:
        h['Authorization'] = f'Bearer {token}'
    elif key.startswith('eyJ'):
        h['Authorization'] = f'Bearer {key}'  # Legacy anon JWT key.
    if extra:
        h.update(extra)
    return h


def _parse_error(response):
    try:
        data = response.json()
        text = str(data.get('msg') or data.get('message') or data.get('error_description') or data.get('error') or 'Permintaan database gagal.')
    except ValueError:
        text = 'Layanan Supabase tidak dapat diakses.'
    raise DatabaseUnavailable(f'Supabase HTTP {response.status_code}: {text[:230]}')


def _request(method, route, *, token=None, params=None, json=None, data=None, headers=None):
    url, _ = _settings()
    full_headers = _headers(token=token, extra=headers)
    try:
        response = requests.request(method, url + route, params=params, json=json, data=data,
                                    headers=full_headers, timeout=30)
    except requests.RequestException as exc:
        raise DatabaseUnavailable('Koneksi Supabase gagal. Periksa jaringan dan URL proyek.') from exc
    if not response.ok:
        _parse_error(response)
    if response.status_code == 204 or not response.content:
        return None
    content_type = response.headers.get('content-type', '')
    return response.json() if 'json' in content_type else response.content


def _set_session(data):
    token = data.get('access_token')
    refresh = data.get('refresh_token')
    user = data.get('user') or {}
    if not token or not user.get('id'):
        raise DatabaseUnavailable('Respons autentikasi belum menghasilkan sesi aktif. Periksa verifikasi email.')
    st.session_state['sb_auth'] = {
        'access_token': token, 'refresh_token': refresh,
        'expires_at': time.time() + int(data.get('expires_in', 3600)),
        'user_id': user['id'], 'email': user.get('email', ''),
    }
    return st.session_state['sb_auth']


def login(email, password):
    result = _request('POST', '/auth/v1/token', params={'grant_type':'password'},
                      json={'email': email.strip(), 'password': password},
                      headers={'Content-Type': 'application/json'})
    return _set_session(result)


def sign_up(email, password):
    return _request('POST', '/auth/v1/signup', json={'email': email.strip(), 'password':password},
                    headers={'Content-Type': 'application/json'})


def logout():
    # No need to expose credentials to app cache; clear this visitor's state.
    st.session_state.pop('sb_auth', None)
    st.session_state.pop('sb_profile', None)


def user_token():
    session = _auth()
    if not session.get('access_token'):
        raise DatabaseUnavailable('Silakan masuk akun terlebih dahulu.')
    if float(session.get('expires_at', 0)) - time.time() < 90:
        if not session.get('refresh_token'):
            logout()
            raise DatabaseUnavailable('Sesi akun berakhir. Silakan login ulang.')
        try:
            updated = _request('POST', '/auth/v1/token', params={'grant_type':'refresh_token'},
                               json={'refresh_token': session['refresh_token']},
                               headers={'Content-Type':'application/json'})
            _set_session(updated)
        except DatabaseUnavailable:
            logout()
            raise DatabaseUnavailable('Sesi berakhir atau tidak dapat diperbarui. Silakan login ulang.')
    return _auth()['access_token']


def profile():
    if not authenticated():
        return None
    data = _request('GET', '/rest/v1/profiles', token=user_token(),
                    params={'id': f'eq.{_auth()["user_id"]}', 'select':'id,email,role', 'limit':1})
    return data[0] if data else None


def is_staff():
    p = profile()
    return bool(p and p.get('role') in ('petugas', 'admin'))


def report_rows(status=None, limit=200):
    params={'select':'*','order':'created_at.desc','limit': min(limit, 500)}
    if status and status != 'Semua':
        params['status'] = 'eq.' + status
    return _request('GET', '/rest/v1/reports', token=user_token(), params=params) or []


def report_events(report_id):
    return _request('GET', '/rest/v1/report_events', token=user_token(),
                    params={'select':'*','report_id':'eq.'+str(report_id),'order':'created_at.desc','limit':80}) or []


def upload_photo(user_id, image_jpeg: bytes, report_id: str):
    if len(image_jpeg) > 10 * 1024 * 1024:
        raise DatabaseUnavailable('Foto hasil pemrosesan masih melebihi 10 MB.')
    path = f'{user_id}/{report_id}.jpg'
    bucket = 'foto-laporan'
    _request('POST', f'/storage/v1/object/{bucket}/{quote(path, safe="/")}',
             token=user_token(), data=image_jpeg,
             headers={'Content-Type':'image/jpeg', 'x-upsert':'false'})
    return path


def download_photo(path):
    if not path:
        return None
    return _request('GET', '/storage/v1/object/authenticated/foto-laporan/' + quote(path, safe='/'),
                    token=user_token())


def submit_report(payload, image_jpeg):
    if not authenticated():
        raise DatabaseUnavailable('Login diperlukan sebelum mengirim laporan.')
    report_id = str(uuid4())
    user_id = _auth()['user_id']
    image_path = upload_photo(user_id, image_jpeg, report_id)
    allowed = ('photo_taken_at','photo_time_source','photo_timezone','latitude','longitude',
               'location_source','weather_source','weather_time','temperature_c',
               'humidity_pct','wind_kmh','rain_24h_mm','class_label','confidence_pct',
               'prob_banyak','prob_minim','prob_sedang','index_value','index_level',
               'model_version','index_method','reporter_note','is_historical')
    row={k:payload[k] for k in allowed if k in payload}
    row.update({'id':report_id, 'reporter_id':user_id, 'photo_path':image_path})
    try:
        inserted = _request('POST', '/rest/v1/reports', token=user_token(), json=row,
                            headers={'Content-Type':'application/json','Prefer':'return=representation'})
    except DatabaseUnavailable:
        try:
            _request('DELETE', '/storage/v1/object/foto-laporan/'+quote(image_path,safe='/'),token=user_token())
        except DatabaseUnavailable:
            pass
        raise
    return inserted[0] if inserted else row


def update_report(report_id, *, status, notes, assigned_to=None):
    if not is_staff():
        raise DatabaseUnavailable('Akun ini tidak memiliki hak akses petugas.')
    patch={'status':status, 'staff_notes':notes}
    # Only admin/staff authorized by RLS; optional assignment (NULL clears it).
    if assigned_to is not None:
        patch['assigned_to']=assigned_to or None
    return _request('PATCH', '/rest/v1/reports', token=user_token(),
                    params={'id':'eq.'+str(report_id)}, json=patch,
                    headers={'Content-Type':'application/json','Prefer':'return=representation'})


def staff_accounts():
    return _request('GET', '/rest/v1/profiles', token=user_token(),
                    params={'select':'id,email,role', 'role':'in.(petugas,admin)', 'order':'email.asc'}) or []

# V8.1 — Draft Smart Camera. Requires supabase_smart_camera_v81.sql migration.
def save_capture_draft(manifest: dict, original_jpeg: bytes):
    """Store private draft and owner-scoped photo, without creating a staff report."""
    if not authenticated():
        raise DatabaseUnavailable('Login diperlukan untuk menyimpan draft di Supabase.')
    if len(original_jpeg)>10*1024*1024:
        raise DatabaseUnavailable('Foto draft melebihi batas 10 MB.')
    draft_id=str(uuid4())
    owner=_auth()['user_id']
    path=f'{owner}/draft-{draft_id}.jpg'
    _request('POST','/storage/v1/object/foto-draft/'+quote(path,safe='/'),
             token=user_token(),data=original_jpeg,
             headers={'Content-Type':'image/jpeg','x-upsert':'false'})
    try:
        response=_request('POST','/rest/v1/capture_drafts',token=user_token(),
               json={'id':draft_id,'owner_id':owner,
                     'photo_taken_at':manifest['captured_at_utc'],
                     'photo_path':path,'capture_data':manifest},
               headers={'Content-Type':'application/json','Prefer':'return=representation'})
    except DatabaseUnavailable:
        try:
            _request('DELETE','/storage/v1/object/foto-draft/'+quote(path,safe='/'),token=user_token())
        except DatabaseUnavailable:
            pass
        raise
    return response[0] if response else {'id':draft_id}


def capture_drafts(limit=30):
    if not authenticated():
        raise DatabaseUnavailable('Login diperlukan untuk membaca draft.')
    return _request('GET','/rest/v1/capture_drafts',token=user_token(),
                    params={'select':'id,created_at,photo_taken_at,photo_path,capture_data',
                            'order':'created_at.desc','limit':min(int(limit),100)}) or []


def load_capture_draft(draft_id):
    rows=_request('GET','/rest/v1/capture_drafts',token=user_token(),
                  params={'id':'eq.'+str(draft_id),
                          'select':'id,photo_path,capture_data','limit':1}) or []
    if not rows:
        raise DatabaseUnavailable('Draft tidak ditemukan atau tidak dapat diakses.')
    row=rows[0]
    photo=_request('GET','/storage/v1/object/authenticated/foto-draft/'+quote(row['photo_path'],safe='/'),token=user_token())
    if not isinstance(photo,bytes):
        raise DatabaseUnavailable('Foto draft tidak ditemukan di Storage.')
    return photo,row['capture_data']


def delete_capture_draft(draft_id):
    """Delete only owner's own draft; RLS protects other users' drafts."""
    rows=_request('GET','/rest/v1/capture_drafts',token=user_token(),
                  params={'id':'eq.'+str(draft_id),
                          'select':'id,photo_path','limit':1}) or []
    if not rows:
        raise DatabaseUnavailable('Draft tidak ditemukan atau tidak memiliki izin.')
    row=rows[0]
    _request('DELETE','/rest/v1/capture_drafts',token=user_token(),
             params={'id':'eq.'+str(draft_id)})
    try:
        _request('DELETE','/storage/v1/object/foto-draft/'+quote(row['photo_path'],safe='/'),token=user_token())
    except DatabaseUnavailable:
        pass   # Database draft removed; orphaned storage can be cleaned later.
