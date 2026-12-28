"""Mock complaints with a topic, used to choose and check the similarity threshold.

The real dataset has no date or neighborhood, so incident detection needs mock data.
"""

# Her konu, aynı olayı farklı kelimelerle anlatan komşular gibi yazıldı
TOPICS = {
    "su_kesintisi": [
        "Sabahtan beri evde su yok", "Musluklar akmıyor, ne zaman düzelecek",
        "Sular yine kesildi, haber veren olmadı", "Üç saattir su kesintisi var",
        "Çocuğu yıkayamadım, çeşmeden damla gelmiyor", "Binada kimsenin suyu akmıyor"],
    "çöp": [
        "Çöpler üç gündür alınmadı", "Konteyner taştı, her yer koku içinde",
        "Çöp kamyonu bu hafta hiç gelmedi", "Sokakta poşetler birikti, toplayan yok",
        "Çöp kutusu dolu, yanına yığıyorlar", "Koku yüzünden cam açamıyoruz, çöpler duruyor"],
    "bar_gürültü": [
        "Köşedeki bar gece üçe kadar müzik çalıyor", "Aşağıdaki mekanın sesinden uyuyamıyoruz",
        "Yüksek sesli müzik her gece devam ediyor", "Eğlence yeri gürültüsü dayanılmaz oldu",
        "Bardan gelen bas sesi duvarları titretiyor", "Canlı müzik gece yarısından sonra da sürüyor"],
    "sokak_lambası": [
        "Sokak lambaları iki gündür yanmıyor", "Akşam sokak zifiri karanlık",
        "Aydınlatma direkleri çalışmıyor", "Gece eve yürürken önümüzü göremiyoruz, ışık yok",
        "Bütün caddenin ışıkları sönük", "Lambalar bozuk, kadınlar yürümeye korkuyor"],
    "köpek": [
        "Başıboş köpekler çocuklara saldırıyor", "Sokakta köpek sürüsü geziyor",
        "Köpekler yüzünden okula gidemiyoruz", "Dün akşam beni üç köpek kovaladı",
        "Sahipsiz köpekler toplansın", "Köpek sürüsü yüzünden dışarı çıkamıyorum"],
    "çukur": [
        "Yolda kocaman bir çukur açıldı", "Asfalt çöktü, arabamın lastiği patladı",
        "Caddedeki göçük her gün büyüyor", "Araçlar çukura düşüyor, kaza olacak",
        "Yolun ortası çökmüş, kimse kapatmıyor", "Bozuk asfalt yüzünden jantım eğildi"],
    "sel": [
        "Yağmurda cadde göle döndü", "Mazgallar tıkalı, su birikiyor",
        "Bodrum katı su bastı", "Yağmur suyu dükkana doldu",
        "Rögar taştı, yol sular altında", "Her yağışta sokağı su basıyor"],
    "sinek": [
        "Sivrisinekten uyuyamıyoruz", "İlaçlama yapılmadığı için her yer sinek",
        "Karasinekler evi bastı", "Sinek için ilaçlama aracı gelsin",
        "Bahçede sinekten oturulmuyor", "Haşere çoğaldı, ilaçlama istiyoruz"],
    "otobüs": [
        "Otobüs bir saattir gelmedi", "Durakta bekliyoruz, sefer iptal mi oldu",
        "Hat çok seyrek, işe geç kaldık", "Şoför durakta durmadan geçti",
        "Sabah seferleri yetersiz, binemiyoruz", "Otobüsler tıklım tıklım ve hep gecikiyor"],
    "park_bakımsız": [
        "Parktaki salıncak kırık", "Çocuk parkının zemini parçalanmış",
        "Oyun alanındaki kaydırak tehlikeli", "Parkın bankları sökülmüş",
        "Çocuklar parkta oynarken yaralanıyor", "Oyun parkı bakımsız, demirleri çıkmış"],
    "kaldırım_işgali": [
        "Dükkanlar kaldırımı kapattı", "Masalar yüzünden yoldan yürüyoruz",
        "Bebek arabasıyla kaldırımdan geçilmiyor, tezgah kurmuşlar",
        "Kafe sandalyelerini yaya yoluna diziyor", "Esnaf kaldırımı işgal ediyor",
        "Yayalara yer kalmadı, her yer tabela ve masa"],
    "kaçak_inşaat": [
        "Yan binaya izinsiz kat çıkıyorlar", "Ruhsatsız inşaat devam ediyor",
        "Kaçak yapı mühürlendi ama çalışma sürüyor", "Çatıya kaçak oda yapıldı",
        "Bu inşaatın izni var mı, tabelası yok", "Gizlice ek bina yapıyorlar"],
    "lağım": [
        "Sokakta lağım kokusu var", "Kanalizasyon taştı", "Pis su kaldırıma akıyor",
        "Gider borusu patlamış, foseptik kokuyor", "Logardan pis koku geliyor",
        "Kanalizasyon tıkandı, evin içi kokuyor"],
    "ağaç": [
        "Ağacın dalları elektrik tellerine değiyor", "Kuru ağaç devrilmek üzere",
        "Dallar cama vuruyor, budansın", "Fırtınada kocaman dal koptu",
        "Budama yapılmadığı için ışığımız kesildi", "Çürük ağaç arabaların üstüne düşecek"],
}
# Eşik ilk 8 konuda seçilir, seçim bittikten sonra hiç görülmemiş 6 konuda sınanır
CALIBRATION = ["su_kesintisi", "çöp", "bar_gürültü", "sokak_lambası",
               "köpek", "çukur", "sel", "sinek"]
CHECK = ["otobüs", "park_bakımsız", "kaldırım_işgali", "kaçak_inşaat", "lağım", "ağaç"]
