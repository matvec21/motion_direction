"""Curated primary-source links; bibliographic review notes are in literature_catalog.tsv."""
from pathlib import Path
R=Path(__file__).resolve().parents[1]
catalog=[x.split('\t') for x in (R/'code/literature_catalog.tsv').read_text(encoding='utf-8').splitlines()]
entries='''1980|Longuet-Higgins, H. C. and Prazdny, K.|https://doi.org/10.1098/rspb.1980.0057
2004|Nister, David|https://doi.org/10.1109/TPAMI.2004.17
1981|Fischler, Martin A. and Bolles, Robert C.|https://doi.org/10.1145/358669.358692
1994|Shi, Jianbo and Tomasi, Carlo|https://doi.org/10.1109/CVPR.1994.323794
1981|Lucas, Bruce D. and Kanade, Takeo|https://www.ri.cmu.edu/publications/an-iterative-image-registration-technique-with-an-application-to-stereo-vision/
1981|Horn, Berthold K. P. and Schunck, Brian G.|https://doi.org/10.1016/0004-3702(81)90024-2
2011|Kneip, Laurent and Chli, Margarita and Siegwart, Roland|https://bmva-archive.org.uk/bmvc/2011/proceedings/paper16/index.html
2014|Troiani, Chiara and Martinelli, Agostino and Laugier, Christian and Scaramuzza, Davide|https://rpg.ifi.uzh.ch/docs/ICRA14_Troiani.pdf
2022|Valtonen Ornhag, Marcus and Persson, Patrik and Wadenback, Marten and Astrom, Kalle and Heyden, Anders|https://arxiv.org/abs/2103.08286
2016|Jaegle, Andrew and Phillips, Stephen and Daniilidis, Kostas|https://doi.org/10.1109/ICRA.2016.7487206
2015|Grabe, Volker and Bulthoff, Heinrich H. and Scaramuzza, Davide and Giordano, Paolo Robuffo|https://rpg.ifi.uzh.ch/docs/IJRR15_Grabe.pdf
2020|Zhong, Shangkun and Chirarattananon, Pakpong|https://arxiv.org/abs/2001.05215
2021|Dinaux, Raoul and Wessendorp, Nikhil and Dupeyroux, Julien and de Croon, Guido|https://arxiv.org/abs/2102.12823
2007|Mourikis, Anastasios I. and Roumeliotis, Stergios I.|https://doi.org/10.1109/ROBOT.2007.364024
2015|Leutenegger, Stefan and Lynen, Simon and Bosse, Michael and Siegwart, Roland and Furgale, Paul|https://doi.org/10.1177/0278364914554813
2017|Forster, Christian and Carlone, Luca and Dellaert, Frank and Scaramuzza, Davide|https://arxiv.org/abs/1512.02363
2018|Qin, Tong and Li, Peiliang and Shen, Shaojie|https://arxiv.org/abs/1708.03852
2020|Geneva, Patrick and Eckenhoff, Kevin and Lee, Woosik and Yang, Yulin and Huang, Guoquan|https://doi.org/10.1109/ICRA40945.2020.9196524
2019|Huai, Zheng and Huang, Guoquan|https://doi.org/10.1177/0278364919853361
2015|Bloesch, Michael and Omari, Sammy and Hutter, Marco and Siegwart, Roland|https://doi.org/10.1109/IROS.2015.7353389
2015|Mur-Artal, Raul and Montiel, J. M. M. and Tardos, Juan D.|https://arxiv.org/abs/1502.00956
2017|Mur-Artal, Raul and Tardos, Juan D.|https://arxiv.org/abs/1610.06475
2021|Campos, Carlos and Elvira, Richard and Rodriguez, Juan J. Gomez and Montiel, Jose M. M. and Tardos, Juan D.|https://arxiv.org/abs/2007.11898
2018|Engel, Jakob and Koltun, Vladlen and Cremers, Daniel|https://arxiv.org/abs/1607.02565
2014|Forster, Christian and Pizzoli, Matia and Scaramuzza, Davide|https://rpg.ifi.uzh.ch/docs/ICRA14_Forster.pdf
2014|Engel, Jakob and Schops, Thomas and Cremers, Daniel|https://vision.in.tum.de/research/vslam/lsdslam
2013|Raguram, Rahul and Chum, Ondrej and Pollefeys, Marc and Matas, Jiri and Frahm, Jan-Michael|https://doi.org/10.1109/TPAMI.2012.257
2019|Barath, Daniel and Noskova, Jana and Matas, Jiri|https://arxiv.org/abs/1803.07469
2020|Barath, Daniel and Noskova, Jana and Ivashechkin, Maksym and Matas, Jiri|https://arxiv.org/abs/1912.05909
2003|Chum, Ondrej and Matas, Jiri and Kittler, Josef|https://doi.org/10.1007/978-3-540-45243-0_31
2005|Chum, Ondrej and Matas, Jiri|https://doi.org/10.1109/CVPR.2005.221
2005|Chum, Ondrej and Werner, Tomas and Matas, Jiri|https://cmp.felk.cvut.cz/~matas/papers/chum-degensac-cvpr05.pdf
2000|Zhang, Zhengyou|https://doi.org/10.1109/34.888718
2013|Furgale, Paul and Rehder, Joern and Siegwart, Roland|https://furgalep.github.io/bib/furgale_iros13.pdf
2010|Huang, Guoquan P. and Mourikis, Anastasios I. and Roumeliotis, Stergios I.|https://doi.org/10.1177/0278364909353640
2008|Mahony, Robert and Hamel, Tarek and Pflimlin, Jean-Michel|https://doi.org/10.1109/TAC.2008.923738
2019|Fonder, Michael and Van Droogenbroeck, Marc|https://midair.ulg.ac.be/
2016|Burri, Michael and others|https://doi.org/10.1177/0278364915620033
2018|Schubert, David and others|https://arxiv.org/abs/1804.06120
2018|Zhang, Zichao and Scaramuzza, Davide|https://rpg.ifi.uzh.ch/docs/IROS18_Zhang.pdf'''.splitlines()
assert len(entries)==len(catalog)==40
bib=[];review=['# Обзор литературы: направление движения и доверие гироскопу','',
'40 работ, сгруппированных по роли в проекте. Записи содержат краткий предметный анализ и ограничение применимости. Это рабочий обзор, а не утверждение о воспроизведении всех методов. Метаданные Crossref автоматически запросить полностью не удалось (HTTP 429); спорные поля томов и страниц не добавлены. Основные близкие работы проверены по страницам авторов/издателей.','',
'| № / ключ | Работа | Авторы, год | Роль | Анализ и ограничение |','|---|---|---|---|---|']
for i,(line,row) in enumerate(zip(entries,catalog),1):
    year,author,url=line.split('|');title,group,note=row
    if i==20:title='Robust Visual Inertial Odometry Using a Direct EKF-Based Approach'
    bib.append('@misc{r%d,\n title={%s},\n author={%s},\n year={%s},\n url={%s}\n}\n'%(i,title,author,year,url))
    review.append(f'| {i} / r{i} | [{title}]({url}) | {author.replace(" and ", "; ")}, {year} | {group} | {note} |')
review+=['','## Вывод для статьи','Ближайшая линия — известное вращение и двухточечная геометрия (7–9). Полные VIO (14–20, 23) уже оценивают смещения, поэтому сама коррекция гироскопа не является новым научным вкладом. Рабочая гипотеза вклада — количественное описание чувствительности направления к малому bias при слабом переносе и проверка дешёвой коррекции в существующем решателе. Робастные оцениватели (3, 27–32) не заменяют модель систематической ошибки. Данные и метрики (37–40) задают проверяемый эксперимент.','',
'## Классы сравнения','1. Полное доверие гироскопу: 2-point RANSAC + SVD.\n2. Адаптивное доверие: тот же решатель с визуальной коррекцией bias/scale.\n3. Визуальная опора: essential matrix + USAC, без гироскопа для направления.\n4. Диагностическая абляция: МНК по всем точкам. OpenVINS остаётся внешним расширением, без приписанных численных результатов.']
(R/'paper/references.bib').write_text('\n'.join(bib),encoding='utf-8')
(R/'LINKREVIEW.md').write_text('\n'.join(review),encoding='utf-8')
