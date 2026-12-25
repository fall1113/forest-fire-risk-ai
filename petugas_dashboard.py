"""Optional staff pages for Forest Fire Risk AI, powered by Supabase RLS."""
from __future__ import annotations

from urllib.parse import urlencode

import pandas as pd
import streamlit as st

import report_database as db

STATUSES = ('Menunggu Verifikasi','Ditugaskan','Dalam Penanganan','Selesai','Ditolak')


def account_page():
    st.title('🔐 Akun Pengguna & Petugas')
    if not db.configured():
        st.info('Database belum aktif. Buat proyek Supabase lalu isi Streamlit Secrets sesuai PANDUAN_V8.md. Analisis AI tetap tersedia tanpa login.')
        return
    if db.authenticated():
        try:
            me = db.profile()
            if me:
                st.success(f'Masuk sebagai {me.get("email", "pengguna")} · Peran: **{me.get("role", "reporter")}**')
            else:
                st.warning('Akun login, tetapi profil tidak tersedia. Jalankan schema.sql terlebih dahulu.')
        except db.DatabaseUnavailable as e:
            st.warning(str(e))
        if st.button('Keluar dari akun', type='secondary'):
            db.logout()
            st.rerun()
        st.caption('Akun petugas dibuat melalui Supabase Auth; hak petugas diberikan oleh admin database, bukan oleh pengguna sendiri.')
        return
    tab1,tab2=st.tabs(['Masuk', 'Daftar Akun'])
    with tab1:
        with st.form('sb_login'):
            email=st.text_input('Email', key='login_email')
            password=st.text_input('Kata sandi', type='password', key='login_password')
            pressed=st.form_submit_button('Masuk', type='primary',use_container_width=True)
        if pressed:
            try:
                db.login(email,password)
                st.success('Login berhasil.')
                st.rerun()
            except db.DatabaseUnavailable as e:
                st.error(str(e))
    with tab2:
        st.caption('Akun baru otomatis berperan sebagai pelapor. Petugas hanya dapat ditetapkan oleh admin.')
        with st.form('sb_signup'):
            email=st.text_input('Email baru',key='new_email')
            pw=st.text_input('Kata sandi baru (minimal 8 karakter)',type='password',key='new_pw')
            confirm=st.text_input('Ulangi kata sandi',type='password',key='confirm_pw')
            do=st.form_submit_button('Daftar akun',use_container_width=True)
        if do:
            if '@' not in email or len(pw)<8 or pw!=confirm:
                st.error('Periksa email, panjang kata sandi, dan konfirmasi kata sandi.')
            else:
                try:
                    db.sign_up(email,pw)
                    st.success('Permintaan pendaftaran diterima. Periksa email verifikasi jika Supabase mengaktifkannya, lalu login.')
                except db.DatabaseUnavailable as e:
                    st.error(str(e))


def _fmt_date(s):
    return (str(s or '').replace('T',' ')[:16])


def _report_dataframe(rows):
    columns=['id','created_at','photo_taken_at','class_label','index_value',
             'index_level','status','latitude','longitude','is_historical']
    names={'id':'ID laporan','created_at':'Dikirim (UTC)','photo_taken_at':'Foto diambil',
           'class_label':'Kelas CNN','index_value':'Indeks (poin)','index_level':'Kategori',
           'status':'Status penanganan','latitude':'Latitude','longitude':'Longitude',
           'is_historical':'Foto lama'}
    return pd.DataFrame([{names[k]:r.get(k) for k in columns} for r in rows])


@st.fragment(run_every='10s')
def _live_staff():
    try:
        rows=db.report_rows(limit=400)
    except db.DatabaseUnavailable as exc:
        st.error(str(exc))
        return
    total=len(rows)
    pending=sum(r.get('status')=='Menunggu Verifikasi' for r in rows)
    doing=sum(r.get('status') in ('Ditugaskan','Dalam Penanganan') for r in rows)
    finished=sum(r.get('status')=='Selesai' for r in rows)
    a,b,c,d=st.columns(4)
    a.metric('Laporan terbaru', total)
    b.metric('Menunggu verifikasi',pending)
    c.metric('Sedang ditangani',doing)
    d.metric('Selesai',finished)
    st.caption('Pembaruan otomatis setiap 10 detik selama halaman aktif. Ringkasan menampilkan maksimal 400 laporan terbaru.')
    if not rows:
        st.info('Belum ada laporan yang masuk ke database.')
        return
    a,b,c=st.columns([1.1,1,1])
    with a:
        state=st.selectbox('Filter status',('Semua',)+STATUSES,key='staff_filter')
    with b:
        level=st.selectbox('Filter kategori indeks',('Semua','RENDAH','SEDANG','TINGGI'),key='staff_level')
    with c:
        historical=st.selectbox('Jenis foto',('Semua','Foto baru','Foto historis'),key='staff_hist')
    filtered=[r for r in rows if (state=='Semua' or r.get('status')==state)
              and (level=='Semua' or r.get('index_level')==level)
              and (historical=='Semua' or bool(r.get('is_historical'))==(historical=='Foto historis'))]
    if not filtered:
        st.info('Tidak ada laporan untuk filter tersebut.')
        return
    st.subheader('📋 Daftar laporan')
    df=_report_dataframe(filtered)
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.download_button('↓ Ekspor laporan CSV',df.to_csv(index=False).encode('utf-8-sig'),
                       file_name='forest_fire_ai_monitoring.csv',mime='text/csv')
    pts=pd.DataFrame([{'lat':r.get('latitude'),'lon':r.get('longitude')}
                      for r in filtered if r.get('latitude') is not None and r.get('longitude') is not None])
    if not pts.empty:
        st.subheader('🗺️ Peta titik laporan')
        st.map(pts,zoom=11,use_container_width=True)
    st.subheader('🔎 Detail & tindak lanjut')
    ids=[r['id'] for r in filtered]
    label_lookup={r['id']:f'{str(r["id"])[:8]} · {_fmt_date(r.get("created_at"))} · {r.get("index_level")}' for r in filtered}
    chosen=st.selectbox('Pilih laporan',ids,format_func=lambda x:label_lookup[x],key='staff_selected')
    record=next(r for r in filtered if r['id']==chosen)
    st.markdown(f'**Kelas:** {record.get("class_label")} · **Indeks eksperimental:** {record.get("index_value")}/100 · **Status:** {record.get("status")}')
    st.caption(f'Waktu foto: {_fmt_date(record.get("photo_taken_at"))} · Waktu cuaca: {record.get("weather_time")} · Sumber: {record.get("weather_source")}')
    st.caption(f'Suhu: {record.get("temperature_c")} °C · RH: {record.get("humidity_pct")} % · Angin: {record.get("wind_kmh")} km/jam · Hujan 24 jam: {record.get("rain_24h_mm")} mm')
    notes=record.get('reporter_note') or ''
    if notes:
        st.info('Catatan pelapor: '+str(notes))
    lat=record.get('latitude')
    lon=record.get('longitude')
    if lat is not None and lon is not None:
        link='https://www.google.com/maps/search/?'+urlencode({'api':'1','query':f'{lat},{lon}'})
        st.link_button('↗ Buka lokasi di Google Maps',link)
    if record.get('is_historical'):
        st.warning('Foto historis: waktu foto berbeda dari waktu pelaporan. Wajib verifikasi kondisi terkini di lapangan.')
    if record.get('photo_path'):
        if st.button('📷 Tampilkan foto laporan', key='show_staff_photo_'+str(chosen)):
            try:
                st.session_state['staff_photo_cached']=(chosen,db.download_photo(record['photo_path']))
            except db.DatabaseUnavailable as exc:
                st.error(str(exc))
        cached=st.session_state.get('staff_photo_cached')
        if cached and cached[0]==chosen and cached[1]:
            st.image(cached[1],caption='Foto telah dibersihkan dari metadata GPS/EXIF sebelum disimpan.',width=420)
    with st.form('staff_update_'+str(chosen)):
        status=st.selectbox('Status penanganan',STATUSES,index=STATUSES.index(record.get('status')) if record.get('status') in STATUSES else 0)
        staff_note=st.text_area('Catatan verifikasi / tindak lanjut',value=record.get('staff_notes') or '',max_chars=1200)
        try:
            accounts=db.staff_accounts()
        except db.DatabaseUnavailable:
            accounts=[]
        account_map={'': 'Belum ditugaskan'}
        account_map.update({p['id']:p.get('email','Petugas') for p in accounts})
        old=record.get('assigned_to') or ''
        assign=st.selectbox('Ditugaskan kepada',list(account_map.keys()),
                            index=list(account_map.keys()).index(old) if old in account_map else 0,
                            format_func=lambda uid:account_map[uid])
        saved=st.form_submit_button('Simpan Tindak Lanjut',type='primary')
    if saved:
        try:
            db.update_report(chosen,status=status,notes=staff_note,assigned_to=assign)
            st.success('Status laporan berhasil diperbarui di database.')
            st.rerun()
        except db.DatabaseUnavailable as exc:
            st.error(str(exc))
    with st.expander('Riwayat perubahan status'):
        try:
            events=db.report_events(chosen)
            if events:
                st.dataframe(pd.DataFrame(events),hide_index=True,use_container_width=True)
            else:
                st.caption('Belum ada perubahan status.')
        except db.DatabaseUnavailable as exc:
            st.warning(str(exc))


def staff_page():
    st.title('🛡️ Monitoring Tim Kebersihan')
    if not db.configured():
        st.warning('Supabase belum dikonfigurasi. Lihat PANDUAN_V8.md. Halaman monitoring belum aktif.')
        return
    if not db.authenticated():
        st.warning('Silakan login di halaman Akun & Login untuk mengakses monitoring petugas.')
        return
    try:
        me=db.profile()
    except db.DatabaseUnavailable as exc:
        st.error(str(exc))
        return
    if not me or me.get('role') not in ('petugas','admin'):
        st.error('Akses ditolak. Akun ini bukan petugas. Hak akses hanya dapat diberikan oleh admin Supabase.')
        return
    st.caption(f'Petugas: {me.get("email")} · Peran: {me.get("role")} · Indeks hanya indikator eksperimental, bukan peringatan kebakaran resmi.')
    _live_staff()
