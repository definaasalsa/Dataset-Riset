## Dataset

Penelitian ini menggunakan **RoCoLe : A robusta coffee leaf images dataset**

| | |
|---|---|
| Sumber | https://data.mendeley.com/datasets/c5yvn32dzg/2 |
| DOI | [10.17632/c5yvn32dzg.2](https://doi.org/10.17632/c5yvn32dzg.2) |
| Pembuat | Parraga-Alava, J., Cusme, K., Loor, A., & Santander, E. (2019) |
| Lisensi | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Citra asli tidak diunggah ke repositori ini karena ukurannya besar. Untuk menjalankan ulang eksperimen, unduh dataset dari tautan di atas, lalu ikuti petunjuk di `notebook/Eksperimen_RoCoLe_CORAL.ipynb`.

**Data yang digunakan:** 1.393 citra (sehat dan karat level 1–4). Kelas tungau merah (167 citra) tidak digunakan. Daftar citra, level, ID tanaman, dan pembagian latih/validasi/uji ada di [`dataset/dataset_riset_kecil.csv`](dataset/dataset_riset_kecil.csv).

**Perubahan dari data asli:** label dipetakan menjadi level 0–4, kelas tungau merah dikeluarkan, dan citra diubah ukurannya menjadi 224×224 piksel saat pelatihan.

**Atribusi:** Parraga-Alava, J., Cusme, K., Loor, A., & Santander, E. (2019). RoCoLe: A robusta coffee leaf images dataset for evaluation of machine learning based methods in plant diseases recognition. *Data in Brief, 25*, 104414. https://doi.org/10.1016/j.dib.2019.104414
