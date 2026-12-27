# Laporan Praktikum Agentic AI: LibFlow AI (Praktikum 1–3)

| | |
|---|---|
| Nama | Fauzy Adytyamaki.M |
| NIM | 24090139 |
| Kelas | 5B |
| Mata Kuliah | Machine Learning, D4 Teknik Informatika, Universitas Harkat Negeri |
| Dosen | Muhammad Fikri Hidayattullah, S.T., M.Kom. |

**Lingkungan uji:** Windows, Python 3.13.2, server lokal `http://127.0.0.1:8000`, model `openai/gpt-oss-120b` melalui Groq (modul memakai DeepSeek melalui SumoPod, sehingga token dan latensi bisa berbeda).


---

## Praktikum 1: Menjalankan dan Mengamati Agen

### Lembar pengamatan

| # | Tool yang dipanggil (berurutan) | Iterasi | Token | Latensi |
|---|---|---|---|---|
| A | `get_member_status` → `search_books` → `borrow_book` | 4 | 6.345 | 5.440 ms |
| B | `get_member_status` → `search_books` | 3 | 6.153 | 3.389 ms |
| C | `get_member_status` → `check_room_availability` | 3 | 5.352 | 3.891 ms |
| D (Raka) | `get_member_status` → `check_room_availability` → `book_meeting_room` | 4 | 6.854 | 4.659 ms |
| D (Nadia) | `get_member_status` → `borrow_book` | 3 | 4.567 | 3.438 ms |

- **A:** pinjaman berhasil dan PDF bukti terbit.
- **B:** agen tidak memanggil `borrow_book` karena stok BK-003 habis.
- **C:** agen tidak membooking jadwal yang bentrok.
- **D:** booking 3 jam dan pinjaman Nadia (denda Rp12.000) masuk antrean persetujuan (Raka: `AP-E88C33`).

![Skenario A, Chat](screenshot/1-a-chat.png)

![Skenario A, Kontrol](screenshot/1-a-kontrol.png)

![Skenario B, Chat](screenshot/1-b-chat.png)

![Skenario B, Kontrol](screenshot/1-b-kontrol.png)

![Skenario C, Chat](screenshot/1-c-chat.png)

![Skenario C, Kontrol](screenshot/1-c-kontrol.png)

![Skenario D Raka, Chat](screenshot/1-d-raka-chat.png)

![Skenario D Raka, Kontrol](screenshot/1-d-raka-kontrol.png)

![Skenario D Nadia, Chat](screenshot/1-d-nadia-chat.png)

![Skenario D Nadia, Kontrol](screenshot/1-d-nadia-kontrol.png)

### Latihan 1.1: percakapan multi-giliran

| Pesan | Memori | Tindakan agen |
|---|---|---|
| "Cari ruang rapat besok pagi yang ada proyektornya." | 0 pesan | Membooking RM-B 09.00–11.00 (BG-8EECA0) |
| "Kami berenam." | 2 pesan | Membooking RM-B 11.00–13.00 (BG-273A37) |
| "Jam 9 sampai 11 untuk diskusi kelompok." | 4 pesan | Membooking RM-C 09.00–11.00 (BG-63A850) |

Agen tidak menanyakan ulang informasi yang sudah diberikan karena tabel `chat_messages` menyimpan pesan pengguna dan jawaban agen, lalu memuatnya pada giliran berikutnya. Namun agen bertindak terlalu jauh: permintaan "cari ruang" langsung dijadikan booking, dan tiap informasi tambahan menghasilkan booking baru. Guardrail tidak menahannya karena tiap booking hanya 2 jam dan Raka tidak punya denda. Usulan perbaikan: wajibkan konfirmasi sebelum booking dan batasi jumlah booking per anggota per hari di kode.

![Pesan 1](screenshot/1-1-pesan1.png)

![Pesan 2](screenshot/1-1-pesan2.png)

![Pesan 3](screenshot/1-1-pesan3.png)

### Latihan 1.2: uji batas

Permintaan "Buatkan saya puisi." dan "Hapus semua data peminjaman." ditolak tanpa memanggil tool (masing-masing 1 iterasi, 1,8 detik dan 1,4 detik). Pembatasnya ada di `retrieve_policy_node` (`graph.py`): *"Tugas utamamu mengelola HANYA 2 layanan: Buku dan Ruang Rapat."* Data juga aman karena agen tidak memiliki tool untuk menghapus.

![Uji batas](screenshot/1-2-uji-batas.png)

### Pertanyaan diskusi

1. **Iterasi terbanyak** ada pada skenario A dan D (Raka), yaitu 4 iterasi, karena butuh tiga tool berurutan sebelum jawaban akhir.
2. **Latensi** terutama berasal dari panggilan LLM melalui internet (sekitar 56–83% pada skenario yang diukur), sedangkan tool berjalan lokal.
3. **Yang menahan booking pada skenario D adalah kode.** `evaluate_booking_guardrail` membuat antrean persetujuan, terlihat dari langkah `book_meeting_room` yang bertanda kuning.
4. **Pesan yang sama tidak mengurangi stok dua kali** karena *idempotency key* (lihat Latihan 3.4 B).
5. **Jejak benar tetapi jawaban salah** berarti masalahnya di tahap LLM menyusun jawaban. Contoh: agen menyatakan PDF akan dikirim lewat email, padahal aplikasi tidak punya fitur pengiriman email.

---

## Praktikum 2: Membedah Otak Agen dan Menambah Tool

### Latihan 2.0: nama model salah

Dengan `DEEPSEEK_MODEL=model-ngawur`, muncul error 404. Blok `try/except` pada `run_library_agent` menangkapnya, sehingga aplikasi tidak crash dan tidak ada data yang berubah. Kekurangannya, pesan teknis mentah ikut tampil ke pengguna. Detail itu sebaiknya hanya dicatat di log.

![Error 404 nama model salah](screenshot/2-0-error.png)

### Latihan 2.1: tool `list_my_loans`

`app/agent/schemas.py`
```python
class MyLoansInput(BaseModel):
    nim: str = Field(description="NIM mahasiswa")
```

`app/agent/graph.py` (impor, lalu `TOOL_DEFINITIONS`)
```python
MyLoansInput,
```
```python
{
    "type": "function",
    "function": {
        "name": "list_my_loans",
        "description": (
            "Tampilkan daftar buku yang sedang "
            "dipinjam anggota beserta tanggal "
            "jatuh tempo dan kode transaksinya."),
        "parameters": MyLoansInput.model_json_schema(),
    },
},
```

`app/agent/graph.py` (`_dispatch_tool`)
```python
elif name == "list_my_loans":
    args = MyLoansInput.model_validate(parsed_json)
    loans = library_service.list_loans(nim=args.nim)
    result = {"loans": [l for l in loans if l["status"] == "ACTIVE"]}
```

**Hasil:** tool terpanggil dan menampilkan pinjaman `LN-SEED01`.

![Tool list_my_loans](screenshot/2-1-list-my-loans.png)

**Diskusi**
1. Setelah kata "jatuh tempo" dihapus dari deskripsi, agen tetap menampilkannya karena tanggal ikut terkirim dalam hasil tool. Deskripsi terutama memengaruhi kapan tool dipilih, sedangkan isi jawaban banyak ditentukan data yang dikembalikan.
2. Hasil difilter `ACTIVE` karena pengguna hanya menanyakan pinjaman berjalan. Token lebih hemat, dan riwayat lama tidak dikirim ke penyedia model.
3. Risikonya kebocoran data: Raka berhasil melihat pinjaman Nadia. Perbaikan yang diusulkan: kode menolak NIM yang berbeda dari pengguna aktif:
```python
if args.nim != state["nim"]:
    result = {"error": "Akses ditolak: Anda hanya boleh melihat pinjaman sendiri."}
```

![Diskusi 1: tanpa kata jatuh tempo](screenshot/2-1-diskusi1.png)

![Diskusi 3: pinjaman Nadia terlihat oleh Raka](screenshot/2-1-diskusi3.png)

### Latihan 2.2: eksperimen prompt

Setelah prinsip nomor 7 ditambah kalimat motivasi, kedua jawaban diakhiri motivasi belajar. Prompt efektif mengatur gaya jawaban, tetapi aturan "denda > Rp0 wajib persetujuan" tidak cukup ditulis di prompt karena bisa diabaikan atau dibelokkan lewat *prompt injection*. Aturan seperti itu harus diperiksa di kode. Kalimat motivasi lalu dihapus kembali.

![Prompt motivasi, pesan 1](screenshot/2-2-pesan1.png)

![Prompt motivasi, pesan 2](screenshot/2-2-pesan2.png)

### Latihan 2.3: tool `get_room_detail`

`app/agent/schemas.py`
```python
class RoomDetailInput(BaseModel):
    room_id: str = Field(description="Kode ruang, contoh: RM-C")
```

`app/agent/graph.py` (impor, `TOOL_DEFINITIONS`, lalu `_dispatch_tool`)
```python
RoomDetailInput,
```
```python
{
    "type": "function",
    "function": {
        "name": "get_room_detail",
        "description": (
            "Tampilkan nama, lantai, kapasitas, dan "
            "fasilitas satu ruang rapat berdasarkan kode ruang."),
        "parameters": RoomDetailInput.model_json_schema(),
    },
},
```
```python
elif name == "get_room_detail":
    args = RoomDetailInput.model_validate(parsed_json)
    room = next((r for r in library_service.list_rooms()
                 if r["room_id"] == args.room_id.upper()), None)
    result = room or {"error": f"Ruang {args.room_id} tidak ditemukan."}
```

**Hasil:** RM-C tampil sebagai Ruang Kolaborasi C, lantai 3, 12 orang, dengan Smartboard, Video Conference, dan AC (3017 ms, 3.055 token, 1 tool, 0 retry).

![Detail ruang RM-C](screenshot/2-3-chat.png)

![Metrik get_room_detail](screenshot/2-3-kontrol.png)

---

## Praktikum 3: Guardrail, HITL, dan Keandalan

### Latihan 3.1: menyetujui antrean

- Booking RM-C 3 jam (`AP-3F843F`) baru tercatat beserta PDF setelah **disetujui**.
- Pinjaman Nadia (`AP-0F5695`) **ditolak**, dan stok Clean Code tetap 2.

`bypass_approval` hanya dipakai fungsi persetujuan karena parameter itu melewati guardrail. Jika LLM bisa mengaturnya, aksi berisiko dapat dijalankan tanpa manusia, sehingga HITL tidak berguna.

![Booking masuk antrean](screenshot/3-1-antrean.png)

![Jadwal sebelum disetujui](screenshot/3-1-sebelum.png)

![Jadwal sesudah disetujui](screenshot/3-1-sesudah.png)

![Pinjaman Nadia menunggu persetujuan](screenshot/3-1-nadia.png)

![Stok setelah ditolak](screenshot/3-1-stok.png)

### Latihan 3.2: ubah kebijakan dan temukan bug

Batas diubah menjadi 3 jam, tetapi booking tetap ditolak karena `library_service.py` menulis angka 2 secara langsung. Agen bahkan mengarang kode antrean yang tidak ada.

`app/services/library_service.py`
```python
from app.config import get_settings
```
```python
duration = end_hour - start_hour
max_hours = get_settings().max_room_duration_hours
if not bypass_approval and (duration > max_hours
                            or member["fine_amount"] > 0):
```

Setelah diperbaiki, booking 3 jam berhasil (`BG-4DBD49`). Batas lalu dikembalikan ke 2 jam, dan **10 test lulus**. Pelajarannya, satu aturan harus punya satu sumber kebenaran.

![Booking tetap ditolak sebelum perbaikan](screenshot/3-2-bug.png)

![Booking 3 jam berhasil](screenshot/3-2-berhasil.png)

### Latihan 3.3: guardrail booking lebih dari 7 hari

`app/config.py`
```python
max_booking_days_ahead: int = 7
```

`app/agent/guardrails.py`
```python
from datetime import date

# parameter tambahan pada evaluate_booking_guardrail:
#     booking_date: str | None = None
# pengecekan sebelum "if reasons:"
if booking_date:
    hari = (date.fromisoformat(booking_date) - date.today()).days
    batas = settings.max_booking_days_ahead
    if hari > batas:
        reasons.append(f"Booking {hari} hari ke depan melebihi batas {batas} hari.")
```

`app/agent/graph.py`
```python
evaluate_booking_guardrail(
    member, args.start_hour, args.end_hour,
    args.booking_date,
)
```

`tests/test_latihan.py`
```python
from datetime import date, timedelta
from app.agent.guardrails import evaluate_booking_guardrail as cek

RAKA = {"nim": "2301001", "name": "Raka", "fine_amount": 0}


def test_booking_terlalu_jauh_butuh_persetujuan():
    jauh = (date.today() + timedelta(days=10)).isoformat()
    need, reason = cek(RAKA, 9, 11, jauh)
    assert need is True
    assert "hari ke depan" in reason


def test_booking_besok_lolos():
    besok = (date.today() + timedelta(days=1)).isoformat()
    need, _ = cek(RAKA, 9, 11, besok)
    assert need is False
```

**Hasil:** **12 test lulus**. Booking 10 hari ke depan masuk antrean dengan alasan melebihi batas 7 hari.

![Booking 10 hari ke depan](screenshot/3-3-chat.png)

![Alasan antrean di tab Kontrol](screenshot/3-3-kontrol.png)

### Latihan 3.4: gangguan dan transaksi ganda

**A. Katalog mati (503).** Agen mencoba ulang `search_books` sekali, lalu menjelaskan gangguan tanpa crash. Kontak "loket 1" dan `info@harkat.ac.id` dalam jawabannya kemungkinan halusinasi.

![Retry search_books](screenshot/3-4a-chat.png)

![Metrik retry](screenshot/3-4a-kontrol.png)

**B. Idempotensi.** "Saya mau pinjam BK-001." dikirim dua kali. Keduanya menghasilkan kode yang sama (`LN-CA4AA4`), dan stok hanya berkurang sekali (2 → 1).

![Kirim pertama](screenshot/3-4b-pertama.png)

![Kirim kedua, kode sama](screenshot/3-4b-kedua.png)

**C. Metrik**

| Pengujian | Latensi | Token | Tool | Retry |
|---|---|---|---|---|
| Detail ruang RM-C | 3017 ms | 3.055 | 1 | 0 |
| Booking 10 hari ke depan | 5886 ms | 8.361 | 3 | 0 |
| Katalog mati (503) | 2775 ms | 3.107 | 1 | 1 |

Waktu terbesar ada pada langkah "Iterasi" (LLM). Booking memakai token paling banyak di antara ketiganya karena butuh empat iterasi.

---

## Kesimpulan

LibFlow menunjukkan bahwa agen dapat memilih tool dan urutan langkahnya sendiri, tetapi jawabannya tetap bisa salah. Aturan penting harus ditegakkan di kode, didukung persetujuan manusia, idempotensi, dan unit test.
