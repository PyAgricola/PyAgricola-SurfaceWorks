###############################################################
#                                                             #
#              Eren K Kısa 2014                               #
#                  Ongar Village -                            #
###############################################################
#                                                             #
#            pyAgricola - Subsidence Module                   #
#                                                 2024        #
###############################################################


# -----------------------------------------------------------------

import os
import sys
import math
import numpy as np

try:
    import ezdxf
except Exception:
    ezdxf = None

try:
    from scipy.spatial import cKDTree
    from scipy.interpolate import LinearNDInterpolator
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


#-------------------------------Hasar Sınıflandırma Sabitleri-----------------------------

# Varsayılan NCB (1975) tipi bina hasar sınıfları.
HASAR_ESIK     = [0.5, 1.0, 2.0, 3.0]
HASAR_ETIKET_TR = ["İhmal edilebilir", "Çok hafif", "Hafif", "Belirgin", "Ciddi"]
HASAR_ETIKET_EN = ["Negligible", "Very slight", "Slight", "Appreciable", "Severe"]
HASAR_RENK      = ["#2ecc71", "#a3d977", "#f1c40f", "#e67e22", "#e74c3c"]

# AutoCAD renk indeksi (ACI): yeşil → kırmızı
RISK_ACI = [3, 92, 2, 30, 1]

# Rapor etiketleri (TR / EN)
_ISTATISTIK_ETIKET = {
    "maks_cokme_m":      ("Maksimum çökme",          "Maximum subsidence",   "m"),
    "maks_egim_mmm":     ("Maksimum eğim",            "Maximum tilt",         "mm/m"),
    "maks_cekme_mmm":    ("Maksimum çekme gerinmi",   "Max tensile strain",   "mm/m"),
    "maks_basma_mmm":    ("Maksimum basma gerinmi",   "Max compressive strain","mm/m"),
    "etkilenen_alan_ha": ("Etkilenen alan",            "Affected area",        "ha"),
    "Cokme_hacmi_m3":    ("Cokme hacmi",               "Trough volume",        "m3"),
}


#=======================================================================================
class DXFOkuma:
    '''
        DXF dosyasından üçgen yüzey ve nokta verisi okuma işlemleri.
        Desteklenen tipler: 3DFACE, MESH, POLYFACE/POLYLINE, POINT
    '''
    def __init__(self, S=None):
        if S == None:
            self.hassasiyet = 2
        else:
            self.hassasiyet = S
        self.ucgenler  = None   # (N,3,3) üçgen dizisi
        self.noktalar  = None   # (M,3) serbest nokta dizisi

#-------------------------------DXF Üçgen Okuma-----------------------------

    def oku(self, dosyayolu):
        '''
            dosyayolu = DXF dosyasının tam yolu (Copy paste saglıklı olur...)
            Doner: (ucgenler (N,3,3), noktalar (M,3))
        '''
        if ezdxf is None:
            raise RuntimeError("ezdxf kurulu degil. Dos 'a 'pip install ezdxf' yaziniz")
        doc = ezdxf.readfile(dosyayolu)
        msp = doc.modelspace()
        ucgenler = []
        noktalar = []

        for e in msp:
            tip = e.dxftype()

            if tip == "3DFACE":
                v = [tuple(e.dxf.vtx0), tuple(e.dxf.vtx1),
                     tuple(e.dxf.vtx2), tuple(e.dxf.vtx3)]
                ucgenler.append([v[0], v[1], v[2]])
                if v[2] != v[3]:
                    ucgenler.append([v[0], v[2], v[3]])

            elif tip == "MESH":
                koşeler = [tuple(p) for p in e.vertices]
                for yuz in e.faces:
                    f = list(yuz)
                    for k in range(1, len(f) - 1):
                        ucgenler.append([koşeler[f[0]], koşeler[f[k]], koşeler[f[k + 1]]])

            elif tip == "POLYLINE" and e.is_poly_face_mesh:
                vlist = [v for v in e.vertices]
                koord = [tuple(v.dxf.location) for v in vlist if not v.is_face_record]
                for v in vlist:
                    if v.is_face_record:
                        idx = [v.dxf.vtx1, v.dxf.vtx2, v.dxf.vtx3, v.dxf.vtx4]
                        idx = [abs(i) - 1 for i in idx if i != 0]
                        if len(idx) >= 3:
                            for k in range(1, len(idx) - 1):
                                ucgenler.append([koord[idx[0]], koord[idx[k]], koord[idx[k + 1]]])

            elif tip == "POINT":
                noktalar.append(tuple(e.dxf.location))

        self.ucgenler = np.array(ucgenler, dtype=float) if ucgenler else np.empty((0, 3, 3))
        self.noktalar = np.array(noktalar, dtype=float) if noktalar else np.empty((0, 3))
        return self.ucgenler, self.noktalar

#-------------------------------Yüzey Enterpolasyonu-----------------------------

    def yuzey_enterpolasyonu(self, koseler):

        if not _HAS_SCIPY:
            raise RuntimeError("scipy gerekli: Dos'a ' pip install scipy' yazınız.")
        if len(koseler) < 3:
            raise ValueError("Yüzey olusturmak için yeterli nokta yok. En az 3 nokta gerekli degil mi... Ama 3 nokta ile de yüzey olusturma be arkadışım...")
        return LinearNDInterpolator(koseler[:, :2], koseler[:, 2])

#-------------------------------Damar Üst/Alt Yüzey Ayrımı-----------------------------

    def damar_yuzey_ayir(self, ucgenler):

        if not _HAS_SCIPY:
            raise RuntimeError("scipy yüklemek gerekli.")
        #-Bu kodu okuyan arkadas scipy 'ın spatial fonksiyonlarını da inceleyebilirsin.. 
        if len(ucgenler) == 0:
            raise ValueError("Damar wireframe'i bulunamadı.")
        a = ucgenler[:, 1] - ucgenler[:, 0]
        b = ucgenler[:, 2] - ucgenler[:, 0]
        nz   = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        orta = ucgenler.mean(axis=1)
        ust  = orta[nz > 0]
        alt  = orta[nz < 0]
        if len(ust) < 3 or len(alt) < 3:
            koseler = ucgenler.reshape(-1, 3)
            f = LinearNDInterpolator(koseler[:, :2], koseler[:, 2])
            return f, f, True
        return (LinearNDInterpolator(ust[:, :2], ust[:, 2]),
                LinearNDInterpolator(alt[:, :2], alt[:, 2]),
                False)


#=======================================================================================
class Cokme:
    '''
        Knothe fonksiyonu ile yüzey çökmesi.
    '''
    def __init__(self, S=None):
        if S == None:
            self.hassasiyet = 2
        else:
            self.hassasiyet = S
        self.W          = None    # çökme gridi 
        self.egim       = None    # tilt (mm/m)
        self.emax       = None    # çekme gerinmi (mm/m)
        self.emin       = None    # basma gerinmi (mm/m)

#-------------------------------Cevher Damar Hacimleri-----------------------------

    def damar_elemanlar(self, ucgenler, topo_interp, grid_cozunurlugu): 
        okuma = DXFOkuma()
        ust, alt, _ = okuma.damar_yuzey_ayir(ucgenler)
        koseler = ucgenler.reshape(-1, 3)
        xmin, ymin = koseler[:, :2].min(0)
        xmax, ymax = koseler[:, :2].max(0)
        gx = np.arange(xmin, xmax + grid_cozunurlugu, grid_cozunurlugu)
        gy = np.arange(ymin, ymax + grid_cozunurlugu, grid_cozunurlugu)
        GX, GY = np.meshgrid(gx, gy)
        P = np.column_stack([GX.ravel(), GY.ravel()])
        tz  = ust(P[:, 0], P[:, 1])
        bz  = alt(P[:, 0], P[:, 1])
        sz  = topo_interp(P[:, 0], P[:, 1])
        g   = tz - bz
        mid = 0.5 * (tz + bz)
        dep = sz - mid
        ok  = np.isfinite(g) & np.isfinite(dep) & (g > 0) & (dep > 0)
        return P[ok], dep[ok], g[ok], grid_cozunurlugu * grid_cozunurlugu

#-------------------------------Çökme Hesabı (Knothe 1/r²)-----------------------------

    def hesapla(self, sorgu_xy, kaynak_xy, derinlik, kalinlik, hucre_alani,
                a, aod_deg=None, tan_beta=None):
        if not _HAS_SCIPY:
            raise RuntimeError("scipy gerekli.")
        if aod_deg is not None:
            R = derinlik * math.tan(math.radians(aod_deg))
        elif tan_beta is not None:
            R = derinlik / float(tan_beta)
        else:
            raise ValueError("aod_deg veya tan_beta verilmeli.")
        Wmax = a * kalinlik
        agac = cKDTree(kaynak_xy)
        Rmax = float(np.nanmax(R))
        W    = np.zeros(len(sorgu_xy))
        komsular = agac.query_ball_point(sorgu_xy, r=Rmax)
        for p, idx in enumerate(komsular):
            if not idx:
                continue
            idx = np.asarray(idx)
            s   = np.hypot(sorgu_xy[p, 0] - kaynak_xy[idx, 0],
                           sorgu_xy[p, 1] - kaynak_xy[idx, 1])
            Ri  = R[idx]
            m   = s <= Ri
            if m.any():
                W[p] = (Wmax[idx][m] / Ri[m] ** 2 *
                        np.exp(-np.pi * s[m] ** 2 / Ri[m] ** 2) * hucre_alani).sum()
        self.W = W
        return W

#-------------------------------Zaman Faktörü-----------------------------

    def zaman_faktoru(self, c, t):
        '''
            Knothe zaman fonksiyonu: W(t) = W_max * (1 - e^(-c*t))
            c = Zaman sabiti
            t = Zaman (yıl veya ay, c ile tutarlı)
        '''
        return 1.0 - math.exp(-c * t)

#-------------------------------Çok Kademeli Süperpozisyon-----------------------------

    def hesapla_cok_kademeli(self, adimlar, sorgu_xy, a, aod_deg=None, tan_beta=None):
        W = np.zeros(len(sorgu_xy))
        for kaynak_xy, derinlik, kalinlik, hucre_alani in adimlar:
            W += self.hesapla(sorgu_xy, kaynak_xy, derinlik, kalinlik,
                              hucre_alani, a, aod_deg=aod_deg, tan_beta=tan_beta)
        return W

#-------------------------------Eğim ve Gerinim-----------------------------

    def egim_gerinim(self, gx, gy, W, B):
        dx = gx[1] - gx[0]
        dy = gy[1] - gy[0]
        Wn = np.nan_to_num(W, nan=0.0)
        dWdy, dWdx = np.gradient(Wn, dy, dx)
        egim = np.hypot(dWdx, dWdy)
        Ux, Uy = B * dWdx, B * dWdy
        dUxdy, dUxdx = np.gradient(Ux, dy, dx)
        dUydy, dUydx = np.gradient(Uy, dy, dx)
        exx = dUxdx; eyy = dUydy
        exy = 0.5 * (dUxdy + dUydx)
        ort = 0.5 * (exx + eyy)
        cap = np.sqrt(((exx - eyy) * 0.5) ** 2 + exy ** 2)
        e1  = ort + cap
        e2  = ort - cap
        emax_    = np.maximum(e1, 0.0)
        emin_    = np.minimum(e2, 0.0)
        emutlak  = np.where(np.abs(e1) >= np.abs(e2), e1, e2)
        self.egim = egim * 1000.0
        self.emax = emax_   * 1000.0
        self.emin = emin_   * 1000.0
        return self.egim, self.emax, self.emin, emutlak * 1000.0

#-------------------------------Kesit Profili-----------------------------

    def kesit_profili(self, gx, gy, alanlar, p0, p1, npts=200):
        from scipy.interpolate import RegularGridInterpolator
        xs   = np.linspace(p0[0], p1[0], npts)
        ys   = np.linspace(p0[1], p1[1], npts)
        dist = np.hypot(xs - p0[0], ys - p0[1])
        pts  = np.column_stack([ys, xs])
        sonu = {}
        for ad, F in alanlar.items():
            f = RegularGridInterpolator((gy, gx), F, bounds_error=False, fill_value=np.nan)
            sonu[ad] = f(pts)
        return dist, sonu, xs, ys

#-------------------------------Cokme İstatistikleri-----------------------------

    def Cokme_istatistikleri(self, gx, gy, W, egim, emax, emin, w_esigi=0.01):
        dx   = float(gx[1] - gx[0])
        dy   = float(gy[1] - gy[0])
        hucre = dx * dy
        Wn   = np.nan_to_num(W)
        mask = Wn > w_esigi
        return {
            "maks_cokme_m":      float(np.nanmax(Wn)),
            "maks_egim_mmm":     float(np.nanmax(np.abs(egim))),
            "maks_cekme_mmm":    float(np.nanmax(emax)),
            "maks_basma_mmm":    float(np.nanmax(-emin)),
            "etkilenen_alan_m2": float(mask.sum() * hucre),
            "etkilenen_alan_ha": float(mask.sum() * hucre / 1e4),
            "Cokme_hacmi_m3":    float(Wn[mask].sum() * hucre),
            "hucre_m2":          hucre,
        }


#=======================================================================================
class Hasar:
    '''
        NCB (1975) tipi yüzey yapısı hasar sınıflandırması.
        Yatay gerinim tabanlı 5 sınıf (0=ihmal edilebilir ... 4=ciddi).
    '''
    def __init__(self, esikler=None, S=None):

        if S == None:
            self.hassasiyet = 2
        else:
            self.hassasiyet = S
        self.esikler = esikler if esikler else HASAR_ESIK

#-------------------------------Hasar Sınıfı Hesaplama-----------------------------

    def siniflandir(self, emax, emin):
        s   = np.maximum(np.abs(np.nan_to_num(emax)), np.abs(np.nan_to_num(emin)))
        cls = np.zeros(s.shape, dtype=int)
        for i, t in enumerate(self.esikler, start=1):
            cls[s >= t] = i
        return cls

#-------------------------------Yapı Risk Değerlendirmesi-----------------------------

    def yapi_riski(self, yapilar, gx, gy, W, egim, emax, emin):
        from scipy.interpolate import RegularGridInterpolator
        def interp(F):
            return RegularGridInterpolator((gy, gx), F, bounds_error=False, fill_value=0.0)
        fW  = interp(W);   fE = interp(egim)
        fEp = interp(emax); fEn = interp(emin)
        sonu = []
        for ad, x, y in yapilar:
            pt   = np.array([[float(y), float(x)]])
            ep   = float(fEp(pt)[0])
            en   = float(fEn(pt)[0])
            smax = max(abs(ep), abs(en))
            cls  = min(sum(1 for t in self.esikler if smax >= t),
                       len(HASAR_ETIKET_TR) - 1)
            sonu.append({
                "ad":        ad,
                "x":         float(x),
                "y":         float(y),
                "cokme_mm":  float(fW(pt)[0]) * 1000.0,
                "egim_mmm":  float(fE(pt)[0]),
                "cekme_mmm": ep,
                "basma_mmm": en,
                "sinif":     cls,
                "etiket":    HASAR_ETIKET_TR[cls],
            })
        return sonu


#=======================================================================================
class Kalibrasyon:

    def __init__(self, S=None):
        if S == None:
            self.hassasiyet = 2
        else:
            self.hassasiyet = S
        self.a       = None
        self.aod_deg = None
        self.rms_m   = None

#-------------------------------Geri Analiz-----------------------------

    def geri_analiz(self, olculen, kaynak_xy, derinlik, kalinlik, hucre_alani,
                    a0=0.7, aod0=35.0,
                    a_sinir=(0.1, 1.0), aod_sinir=(10.0, 60.0)):
        '''
            olculen     = [(x, y, gozlenen_cokme_m), ...] izleme noktaları
            kaynak_xy   = Elemanter hacim koordinatları
            a0, aod0    = Başlangıç tahminleri
            a_sinir     = (min, maks) çökme faktörü
            aod_sinir   = (min, maks) açılım açısı (derece)
            Doner: {"a", "aod_deg", "rms_m", "n", "artiklar"}
        '''
        from scipy.optimize import least_squares
        cokme_obj = Cokme()
        M    = np.array([(x, y, w) for x, y, w in olculen], float)
        qxy  = M[:, :2]
        obs  = M[:, 2]
        def artik(p):
            a, aod = p
            tahmin = cokme_obj.hesapla(qxy, kaynak_xy, derinlik, kalinlik,
                                       hucre_alani, a, aod_deg=aod)
            return tahmin - obs
        sol = least_squares(artik, [a0, aod0],
                            bounds=([a_sinir[0], aod_sinir[0]],
                                    [a_sinir[1], aod_sinir[1]]))
        r = artik(sol.x)
        self.a       = float(sol.x[0])
        self.aod_deg = float(sol.x[1])
        self.rms_m   = float(np.sqrt(np.mean(r ** 2)))
        return {"a": self.a, "aod_deg": self.aod_deg,
                "rms_m": self.rms_m, "n": len(obs), "artiklar": r.tolist()}


#=======================================================================================
class DXFAktar:
    def __init__(self, S=None):
        if S == None:
            self.hassasiyet = 2
        else:
            self.hassasiyet = S
        self.cizgi_sayisi = 0

#-------------------------------İç Yardımcı: Kontur Segmentleri-----------------------------

    def _kontur_segmentleri(self, gx, gy, alan, seviyeler):
        
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        fig = Figure()
        ax  = fig.subplots()
        cs  = ax.contour(gx, gy, alan, levels=seviyeler)
        try:
            tumsegs = cs.allsegs
            csev    = list(cs.levels)
        except AttributeError:
            tumsegs = [[p.vertices for p in cs.get_paths()]]
            csev    = list(seviyeler)
        sonu = []
        for li, sev in enumerate(csev):
            if li < len(tumsegs):
                sonu.append((float(sev), tumsegs[li]))
        return sonu

#-------------------------------Hasar Sınır Çizgileri DXF-----------------------------

    def sinir_cizgileri_aktar(self, yol, gx, gy, W, topo_interp, B,
                               gerinim_esik=None, etiket_yaz=True, cizgi_kalinligi=0.5):
        '''

            yol             = Çıktı DXF dosyası
            gx, gy          = grid eksenleri (1B diziler)
            W               = Çökme gridi (m)
            topo_interp     = Topografya — z koordinatı için
            B               = Yatay yer değiştirme faktörü (m)
            gerinim_esik    = [e1,e2,e3,e4] mm/m — verilmezse HASAR_ESIK kullanılır
            cizgi_kalinligi = DXF lineweight (varsayılan 0.5 mm)

            Katmanlar:
              RISK_SINIR_1  → Çok hafif / Very slight   (ACI 92 açık yeşil)
              RISK_SINIR_2  → Hafif / Slight            (ACI  2 sarı)
              RISK_SINIR_3  → Belirgin / Appreciable    (ACI 30 turuncu)
              RISK_SINIR_4  → Ciddi / Severe            (ACI  1 kırmızı)
              RISK_ETIKET   → Sınır etiketleri          (ACI  7 beyaz/siyah)

            Doner: {"cizgi": toplam_cizgi_sayisi, "katmanlar": [...]}
        '''
        if ezdxf is None:
            raise RuntimeError("ezdxf kurulu değil.")

        # Eğim + gerinim hesabı
        cokme_obj = Cokme()
        hasar_obj = Hasar(gerinim_esik)
        egim, emax, emin, _ = cokme_obj.egim_gerinim(gx, gy, W, B)

        # Maksimum gerinim (çekme ve basmanın büyüğü)
        s = np.maximum(
            np.abs(np.nan_to_num(emax)),
            np.abs(np.nan_to_num(emin)))

        # Kullanılacak eşikler
        esikler = list(gerinim_esik or HASAR_ESIK)   # [0.5, 1.0, 2.0, 3.0]

        # Katman tanımları: (sınır_seviyesi, katman_adı, ACI_rengi, etiket)
        # Sınır i, sınıf i ile i+1 arasındaki geçiş çizgisidir
        katman_tanim = [
            (esikler[0], "RISK_SINIR_1", 92, "Çok hafif / Very slight"),
            (esikler[1], "RISK_SINIR_2",  2, "Hafif / Slight"),
            (esikler[2], "RISK_SINIR_3", 30, "Belirgin / Appreciable"),
            (esikler[3], "RISK_SINIR_4",  1, "Ciddi / Severe"),
        ]

        # DXF belgesi
        doc = ezdxf.new()
        msp = doc.modelspace()
        for _, kat, aci, _ in katman_tanim:
            doc.layers.add(kat, color=aci)
        doc.layers.add("RISK_ETIKET", color=7)

        ncizgi = 0
        yazilan_katmanlar = []

        def topo_z(x, y):
            z = topo_interp(float(x), float(y))
            return float(z) if np.isfinite(z) else 0.0

        for seviye, kat_adi, aci_renk, etiket_metni in katman_tanim:
            # Kontur segmentlerini al
            segmentler = self._kontur_segmentleri(gx, gy, s, [seviye])
            kat_cizgi  = 0

            for _, segs in segmentler:
                for seg in segs:
                    if len(seg) < 2:
                        continue
                    # Her noktaya topografya z'si ekle → 3B
                    pts3d = []
                    for x, y in seg:
                        pts3d.append((float(x), float(y), topo_z(x, y)))

                    msp.add_polyline3d(
                        pts3d,
                        dxfattribs={"layer": kat_adi, "color": aci_renk})
                    kat_cizgi += 1
                    ncizgi    += 1

                # Etiket: en uzun segmentin ortasına TEXT
                if etiket_yaz and segs:
                    en_uzun = max(segs, key=len)
                    if len(en_uzun) >= 2:
                        orta = en_uzun[len(en_uzun) // 2]
                        ex, ey = float(orta[0]), float(orta[1])
                        ez = topo_z(ex, ey)
                        txt = msp.add_text(
                            "%g mm/m  —  %s" % (seviye, etiket_metni),
                            dxfattribs={"layer": "RISK_ETIKET",
                                        "color": aci_renk,
                                        "height": 2.0})
                        txt.set_placement((ex, ey, ez))

            if kat_cizgi > 0:
                yazilan_katmanlar.append(kat_adi)

        doc.saveas(yol)
        self.cizgi_sayisi = ncizgi
        return {"cizgi": ncizgi, "katmanlar": yazilan_katmanlar}


#=======================================================================================
if __name__ == "__main__":

    Okuma  = DXFOkuma()
    Hesap  = Cokme()
    Zarar  = Hasar()
    Kalibr = Kalibrasyon()
    Cikti  = DXFAktar()
