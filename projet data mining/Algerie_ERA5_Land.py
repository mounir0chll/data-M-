# %% [markdown]
# # Température en Algérie · Prévoir le mois suivant et suivre les régions climatiques
#
#
# En mars, il peut déjà faire chaud au sud alors que le nord reste frais. Une méthode qui apprend simplement la saison peut donc obtenir un bon score. **Avec les onze mesures du mois courant et le calendrier, prévoit-on mieux la classe du mois suivant qu’avec les moyennes historiques locales ?** Une seconde question se pose à l’échelle du pays. **Retrouve-t-on les mêmes régions lorsqu’on regroupe les cycles annuels de température et de rayonnement de 2015 à 2025 ?**
#
# **Période étudiée** · Janvier 2015 à décembre 2025, soit 132 mois. Avec les observations de novembre 2025, on prévoit la dernière classe vérifiable, celle de décembre 2025.
#
# **Plan du projet**
#
# | Repère | Travail réalisé | Résultat à retrouver |
# |---|---|---|
# | 0 | Imports et configuration | Bibliothèques, chemins et reproductibilité |
# | 1.1 | Exploratory Data Analysis | Grille d’origine, données manquantes, saisons et contrastes régionaux |
# | 1.2 | Data Preprocessing | Masque de l’Algérie, réduction par quatre, unités et contrôle des cumuls |
# | 1.3 | Feature Engineering | Observations mensuelles pour la prévision et profils annuels pour le clustering |
# | 2.1 à 2.3 | Supervised Machine Learning Algorithms | Six modèles, rééquilibrage, réglage bayésien et test chronologique |
# | 3.1 à 3.4 | Unsupervised Machine Learning (Clustering) | Quatre méthodes, réglage sur deux années, comparaison annuelle avec et sans ACP, choix |
# | 3.5 | Évolution sur la décennie | Cartes, transitions et interprétation des variations observées |
# | Annexe A | Vérification de l’énoncé | Contrôles exécutés et renvois aux sections correspondantes |
#
# La table des matières de JupyterLab permet de rejoindre directement une section. Les titres des étapes reprennent ceux de l’énoncé. Les explications et les interprétations sont en français.

# %% [markdown]
# ## 0. Imports et configuration
#
# Pour reproduire les résultats, ouvrir le carnet à côté du dossier `data`, installer les bibliothèques de `requirements.txt` et exécuter les cellules dans l’ordre. Les calculs utilisent le processeur. Les tableaux et figures sont régénérés dans `results`. Les commentaires chiffrés concernent l’extraction livrée.

# %%
# Installation facultative · décommenter puis redémarrer le noyau si nécessaire
# %pip install "numpy>=2" "pandas>=2.2" "matplotlib>=3.9" netCDF4 scipy "scikit-learn>=1.6" threadpoolctl ipython ipykernel jupyterlab nbconvert nbclient nbformat

# %%
from pathlib import Path
import os, gc, json, time, sys
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path as Polygon
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from netCDF4 import Dataset, num2date
from IPython.display import display, Markdown
from threadpoolctl import threadpool_limits
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn import metrics as mt

# Apprentissage supervisé
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance

# Réduction de dimension, clustering et suivi des groupes
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import linkage, cut_tree, dendrogram
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.stats import norm
from sklearn.model_selection import StratifiedShuffleSplit

# %% [markdown]
# On fixe la graine utilisée pour les tirages et les initialisations. Le calcul des distances est limité en mémoire. Les deux fonctions suivantes conservent les figures et les tableaux nécessaires pour vérifier les résultats.

# %%
SEED = 42
limits = threadpool_limits(limits=1)
DATA, OUT = Path('data'), Path('results')
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
pd.options.display.float_format = '{:,.4f}'.format
pd.options.display.max_columns = 24
bleu, vert, orage, encre = '#356699', '#087f76', '#c7542d', '#18364c'
palette = [bleu, '#efba59', orage]
mois_fr = 'Jan Fév Mar Avr Mai Juin Juil Août Sep Oct Nov Déc'.split()
plt.rcParams.update({'figure.dpi':105, 'font.size':10, 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.titleweight':'bold', 'axes.titlecolor':encre,
    'axes.labelcolor':encre, 'axes.edgecolor':'#a6b8c0', 'text.color':encre,
    'axes.titlesize':12, 'axes.titlepad':10, 'legend.frameon':False})
def figure(fig, nom):
    fig.savefig(FIG / (nom+'.png'), dpi=155, bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close(fig)

def table(df, nom, index=True):
    df.to_csv(OUT / (nom+'.csv'), index=index, encoding='utf-8-sig')

print('Python',sys.version.split()[0], '· scikit-learn',sklearn.__version__)

# %% [markdown]
# ## 1. Step 1 — Data Analysis and Preprocessing
#
# On commence par caractériser les données à leur résolution d’origine. On construit ensuite une grille commune de blocs et deux jeux de données adaptés aux objectifs de prévision et de regroupement.

# %% [markdown]
# ### 1.1 Exploratory Data Analysis

# %% [markdown]
# #### 1.1.1 Sources, dates et dictionnaire des variables
#
# Le [Climate Data Store de Copernicus](https://doi.org/10.24381/cds.68d2bb30) fournit les réanalyses mensuelles ERA5-Land. La demande porte sur les douze variables du tableau ci-dessous, le produit *Monthly averaged reanalysis*, tous les mois à 00 h UTC et la fenêtre nord 37,1°, ouest −8,7°, sud 18,9°, est 12°. Le fichier [Simplemaps](https://simplemaps.com/gis/country/dz) décrit le contour du pays. Une réanalyse combine informations observées et modélisées. Les points de la grille ne sont donc pas autant de stations indépendantes.
#
# Chaque variable est un tableau **temps × latitude × longitude**. On vérifie l’espacement, l’ordre chronologique et les unités avant d’extraire les valeurs. Le mois et l’année seront dérivés de la date. Les coordonnées identifieront les points et serviront aux cartes.

# %%
meteo = ['d2m','slhf','ssr','str','sshf','ro','e','u10','v10','sp','tp']
champs = ['t2m'] + meteo
cumuls = ['slhf','ssr','str','sshf','ro','e','tp']
noms = ['Température à 2 m','Point de rosée à 2 m','Flux de chaleur latente',
        'Rayonnement solaire net','Rayonnement thermique net','Flux de chaleur sensible',
        'Ruissellement','Évaporation totale','Vent zonal à 10 m','Vent méridien à 10 m',
        'Pression en surface','Précipitations totales']
fichier, = DATA.glob('*.nc')
def dates_nc(ds):
    t = ds['valid_time']
    d = num2date(t[:],t.units,only_use_cftime_datetimes=False)
    return pd.DatetimeIndex(d).as_unit('ns')

with Dataset(fichier) as ds:
    dates = dates_nc(ds)
    lat, lon = (np.asarray(ds[v][:]) for v in ['latitude','longitude'])
    assert all(ds[v].dimensions == ('valid_time','latitude','longitude') for v in champs)
    unites = [ds[v].units for v in champs]
    assert 'moda' in ds.history
assert dates.equals(pd.date_range('2015-01-01','2025-12-01',freq='MS'))
assert np.allclose(np.diff(lat),-0.1) and np.allclose(np.diff(lon),0.1)
dico = pd.DataFrame({'Mesure':noms, 'Source':unites,
    'Analyse':['°C','°C']+['W/m²']*4+['mm/j']*2+['m/s']*2+['hPa','mm/j']},index=champs)
print(f'{fichier.name} · {dates[0]:%m/%Y} à {dates[-1]:%m/%Y}')
print(f'{len(dates)} mois consécutifs · {len(lat)} × {len(lon)} points')
dico.insert(0, 'Variable demandée', [
    '2-meter temperature', '2m dewpoint temperature', 'Surface latent heat flux',
    'Surface net solar radiation', 'Surface net thermal radiation',
    'Surface sensible heat flux', 'Runoff', 'Total evaporation',
    '10m u-component of wind', '10m v-component of wind',
    'Surface pressure', 'Total precipitation'])
display(dico)
table(dico,'01_variables')

# %% [markdown]
# #### 1.1.2 Couverture spatiale et données manquantes à 0,1°
#
# Le fichier couvre un rectangle qui inclut la mer et des territoires voisins. On repère les centres situés à l’intérieur du polygone de l’Algérie. On peut ainsi distinguer les points hors zone des valeurs manquantes dans la zone étudiée. On vérifie aussi si les lacunes changent d’un mois à l’autre.

# %%
geo = json.loads((DATA/'dz.json').read_text(encoding='utf8'))
geom, = [f['geometry'] for f in geo['features']]
assert geom['type']=='Polygon' and len(geom['coordinates'])==1
bord = np.asarray(geom['coordinates'][0])
xx, yy = np.meshgrid(lon,lat)
pays = Polygon(bord).contains_points(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape)

with Dataset(fichier) as ds:
    ds.set_auto_mask(False)
    terre = pays & np.isfinite(ds['t2m'][0])

def explorer_grille():
    lignes = []
    with Dataset(fichier) as ds:
        ds.set_auto_mask(False)
        for v in champs:
            a = ds[v][:][:,pays]
            valides = np.isfinite(a) & (np.abs(a)<1e25)
            mesures = a[valides]
            lignes.append([v,ds[v].units,mesures.size,int((~valides).sum()),
                           int((~valides).all(axis=0).sum()),mesures.min(),
                           np.median(mesures),mesures.max()])
    return pd.DataFrame(lignes,columns=['Variable','Unité brute','Valides','Manquantes',
                   'Points toujours vides','Min','Médiane','Max']).set_index('Variable')

audit_brut = explorer_grille()
print('Mois en double',dates.duplicated().sum(), '· centres en Algérie',pays.sum())
display(audit_brut)
table(audit_brut,'01b_grille_native')
assert (audit_brut['Manquantes']==audit_brut['Points toujours vides']*len(dates)).all()

# %%
vides = pays & ~terre
print('Centres vides',vides.sum(),'· latitude min/max',yy[vides].min(),yy[vides].max())
assert vides.sum()==audit_brut.loc['t2m','Points toujours vides']
fig,ax=plt.subplots(figsize=(10,2.6),layout='constrained')
nord=terre & (yy>=34.8)
ax.scatter(xx[nord],yy[nord],s=3,color='#bad6de')
ax.plot(*bord.T,color=encre,lw=.8)
ax.scatter(xx[vides],yy[vides],marker='x',color=orage,label='Centre sans mesure')
ax.set(xlim=(-2.5,9),ylim=(34.8,37.5),xlabel='Longitude (°)',ylabel='Latitude (°)')
ax.legend(loc='upper left')
ax.set_title('Masque national et grille terrestre · zoom sur le littoral',loc='left')
figure(fig,'01d_littoral')

# %% [markdown]
# Les 12 points sans valeur se retrouvent chaque mois, entre 35,3° et 37,0° de latitude nord. Il s’agit donc de lacunes spatiales permanentes. On les exclut des moyennes de voisinage. Les valeurs de rayonnement et de flux restent ici dans leurs unités d’origine. Leur qualité temporelle sera contrôlée en 1.2.3.

# %% [markdown]
# #### 1.1.3 Distribution des températures et saisonnalité avant agrégation
#
# Sur les années 2015 à 2020, on compare la distribution des températures à 2 m de janvier et de juillet, puis le cycle annuel dans trois bandes de latitude. Les températures sont converties en °C pour la lecture. Les analyses exploratoires de référence utilisent les années d’apprentissage afin de garder les dernières années pour l’évaluation.

# %%
base = dates.year<=2020
with Dataset(fichier) as ds:
    ds.set_auto_mask(False)
    t_native = ds['t2m'][:base.sum()][:,terre]-273.15

lat_native = yy[terre]
bandes = np.select([lat_native>=33,lat_native>=26],['Nord','Centre'],default='Sud')
fig,axs = plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
for mois,c in [(1,bleu),(7,orage)]:
    bloc_mois = t_native[dates[base].month==mois].ravel()
    axs[0].hist(bloc_mois,bins=np.arange(-5,48),density=True,alpha=.75,
                color=c,label=mois_fr[mois-1])
for zone,c in zip(['Nord','Centre','Sud'],[bleu,vert,orage]):
    f = bandes==zone
    serie = np.average(t_native[:,f],axis=1,weights=np.cos(np.deg2rad(lat_native[f])))
    axs[1].plot(range(1,13),serie.reshape(-1,12).mean(0),'o-',c=c,ms=4,label=zone)
axs[0].set(xlabel='Température (°C)',ylabel='Densité',title='Janvier et juillet · grille à 0,1°')
axs[1].set(xticks=[1,4,7,10],xticklabels=['Jan','Avr','Juil','Oct'],
           ylabel='Température (°C)',title='Cycle moyen par bande de latitude')
for ax in axs:
    ax.legend(fontsize=8)
figure(fig,'00_exploration_native')
del t_native,bloc_mois

# %% [markdown]
# La température augmente nettement entre janvier et juillet. Le nord reste globalement plus frais que les deux autres bandes. Le calendrier peut donc être un prédicteur très informatif. Nous comparerons les modèles à une référence saisonnière locale en 2.3.

# %% [markdown]
# #### 1.1.4 Relations entre température et rayonnement selon la région
#
# On rapproche les deux variables du futur clustering sur la grille native. La corrélation ci-dessous porte sur les 72 moyennes mensuelles de chaque bande. Les températures et les rayonnements sont exprimés en °C et en W/m². Le signe du flux reste celui du fichier.

# %%
def moyennes_natives(v):
    with Dataset(fichier) as ds:
        ds.set_auto_mask(False)
        valeurs = ds[v][:base.sum()][:,terre]
    return pd.DataFrame({z:np.average(valeurs[:,bandes==z],axis=1,
        weights=np.cos(np.deg2rad(lat_native[bandes==z])))
        for z in ['Nord','Centre','Sud']},index=dates[base])

temp_reg = moyennes_natives('t2m')-273.15
ray_reg = moyennes_natives('str')/86400
regions_brutes = pd.DataFrame({'T (°C)':temp_reg.mean(),'R (W/m²)':ray_reg.mean(),
         'Pearson T et R':temp_reg.corrwith(ray_reg),
         'Spearman T et R':temp_reg.corrwith(ray_reg,method='spearman')})
display(regions_brutes.round(3))
table(regions_brutes,'01c_regions_natives')

# %% [markdown]
# Dans les trois bandes, les mois les plus chauds tendent à présenter un rayonnement thermique net plus négatif. On vérifiera après agrégation si le gradient géographique est préservé, puis si la relation avec la température du mois suivant subsiste une fois retiré le cycle saisonnier.

# %% [markdown]
# ### 1.2 Data Preprocessing

# %% [markdown]
# #### 1.2.1 Masque national et agrégation de quatre points voisins
#
# Nous interprétons le facteur quatre comme **quatre points par bloc complet**. Deux lignes et deux colonnes donnent une seule moyenne arithmétique. Un bloc de 4 × 4 diviserait le nombre de points par seize. Le masque du pays est appliqué **avant** la moyenne. On complète la dernière ligne impaire avec du vide pour préserver le bord sud.
#
# Le point dessiné est le barycentre des centres participants. Un bloc côtier peut contenir moins de quatre valeurs. Pour les bilans territoriaux, on lui attribuera un poids égal à la somme des cosinus des latitudes de ses points valides. Cela approxime l’aire sur une grille régulière en degrés.

# %%
def blocs(a):
    h,w = a.shape[-2:]
    a = np.pad(a, [(0,0)]*(a.ndim-2)+[(0,h%2),(0,w%2)], constant_values=0)
    return a.reshape(*a.shape[:-2],(h+1)//2,2,(w+1)//2,2).sum(axis=(-3,-1))

nb_pts = blocs(terre)
garde = nb_pts > 0
def centres(val):
    return blocs(val*terre)[garde] / nb_pts[garde]

sites = pd.DataFrame({'lon':centres(xx), 'lat':centres(yy), 'points':nb_pts[garde],
                      'poids':blocs(terre*np.cos(np.deg2rad(yy)))[garde]})
sites.index.name = 'bloc'
N = len(sites)
poids = sites.poids.to_numpy()
print(f'{pays.sum()} centres dans le pays, {terre.sum()} valides, {N} blocs conservés.')
print('Blocs sans donnée au départ :', int(((blocs(pays)>0)&~garde).sum()))
display(sites.groupby('points').size().rename('Blocs').to_frame())
table(sites,'02_grille')

# %%
def agreger(ds, nom):
    # Lecture variable par variable pour limiter la mémoire.
    ds.set_auto_mask(False)
    a = np.asarray(ds[nom][:],dtype='float32')
    ok = np.isfinite(a) & (np.abs(a)<1e25) & pays
    assert np.all(ok == terre), f'Masque variable à vérifier pour {nom}'
    return blocs(np.where(ok,a,0.0))[:,garde] / nb_pts[garde].astype('float32')

with Dataset(fichier) as ds:
    brut = {v:agreger(ds,v) for v in champs}
    i,j = np.argwhere(nb_pts==4)[0]
    position = np.flatnonzero(np.flatnonzero(garde)==i*garde.shape[1]+j)[0]
    carre = ds['t2m'][0,2*i:2*i+2,2*j:2*j+2]
    assert np.isclose(carre.mean(),brut['t2m'][0,position])
print('Exemple de quatre températures en K',carre.round(3),sep='\n')
print('Moyenne du bloc en K',round(float(brut['t2m'][0,position]),3))
assert sum(a.size for a in brut.values())==len(champs)*N*len(dates)

# %% [markdown]
# **Contrôle de la grille.** Le masque délimite 21 257 points. Douze d’entre eux sont hors du masque terrestre d’ERA5-Land et trois blocs ne contiennent finalement aucune mesure. On écarte ces blocs vides. Les 5 422 blocs restants, dont 5 199 complets, ont une couverture constante sur les 132 mois pour les douze variables. Cela évite d’inventer une température côtière ou de changer de territoire en cours de série.

# %% [markdown]
# #### 1.2.2 Vérifications physiques et conversion des unités
#
# Les cumuls du produit mensuel *moda* se rapportent à un jour moyen. On divise les énergies par 86 400 secondes pour obtenir des W/m² et on multiplie les hauteurs en mètres par 1 000 pour obtenir des mm/j. Les températures passent en °C et la pression en hPa. On conserve le signe d’origine des flux. Un rayonnement thermique net plus négatif traduit une perte nette plus forte vers le haut. [Documentation ERA5-Land, rubriques « Monthly means » et « Known issues »](https://confluence.ecmwf.int/pages/viewpage.action?pageId=462911184).

# %%
for v in ['t2m','d2m','sp']:
    assert (brut[v]>0).all()
for v in ['tp','ro']:
    assert (brut[v]>=0).all()
for v in ['t2m','d2m']:
    brut[v] -= 273.15
for v in ['slhf','ssr','str','sshf']:
    brut[v] /= 86400
for v in ['ro','e','tp']:
    brut[v] *= 1000
brut['sp'] /= 100
print('Valeurs manquantes après masque spatial',sum(np.isnan(a).sum() for a in brut.values()))
print('Point de rosée supérieur à T + 0,1 °C',int((brut['d2m']>brut['t2m']+0.1).sum()))
print(f'{N*len(dates):,} observations bloc-mois')

# %% [markdown]
# #### 1.2.3 Détection de la rupture dans les cumuls ERA5-Land
#
# L’ECMWF signale une erreur de calcul pour **toutes les variables accumulées de septembre 2022 à février 2024 inclus**. Avant de prendre une décision, comparons la médiane spatiale de chaque mois à celle du même mois sur 2015–2020. Ainsi, on ne confond pas le passage de l’été à l’hiver avec un problème de mesure. La température sert de témoin.

# %%
suspect = (dates>='2022-09') & (dates<='2024-02')
med = pd.DataFrame({v:np.median(a,axis=1) for v,a in brut.items()},index=dates)
ref = med.loc[base].groupby(dates[base].month).median()
ecart = med - ref.loc[dates.month].to_numpy()
ratio = med[cumuls]/ref.loc[dates.month,cumuls].to_numpy()
audit = pd.DataFrame({'Rapport avant':ratio.loc[dates<'2022-09'].median(),
                      'Pendant':ratio.loc[suspect].median(),
                      'Après':ratio.loc[dates>'2024-02'].median()})
display(audit.round(3))
table(audit,'03_anomalie_cumuls')
fig,axs = plt.subplots(2,1,figsize=(11,4.5),sharex=True,layout='constrained')
for ax,v,c,unite in zip(axs,['str','t2m'],[orage,bleu],['W/m²','°C']):
    ax.axvspan(pd.Timestamp('2022-09-01'),pd.Timestamp('2024-03-01'),color='#ffe5ca')
    ax.plot(dates,ecart[v],color=c,lw=1.7)
    ax.axhline(0,color=encre,lw=.7)
    ax.set_ylabel(f'{v} · {unite}')
axs[0].set_title('Écart à la médiane du mois de référence  ·  période signalée en orange',loc='left')
axs[1].set_xticks(dates[::12],dates[::12].strftime('%Y'))
axs[1].set_xlim(dates[0],dates[-1])
figure(fig,'01_controle_ecmwf')

# %% [markdown]
# **Moyennes mensuelles avant correction.** Chaque point est la moyenne des blocs terrestres disponibles, à poids égaux. On garde les unités propres à chaque série. Une chute simultanée des amplitudes de plusieurs cumuls pendant la zone orange motive le contrôle de qualité. La température et la pression servent de témoins.

# %%
mensuel=pd.DataFrame({v:a.mean(axis=1,dtype=float) for v,a in brut.items()},index=dates)
table(mensuel,'41_moyennes_avant_correction')
fig,axes=plt.subplots(4,3,figsize=(12,8),layout='constrained',sharex=True)
for ax,v in zip(axes.flat,champs):
    ax.axvspan(dates[suspect][0],pd.Timestamp('2024-03-01'),color='#ffe5ca')
    ax.plot(dates,mensuel[v],color=orage if v in cumuls else bleu,lw=1.1)
    ax.set_title(v+' · '+dico.loc[v,'Analyse'],loc='left',fontsize=10)
    ax.set_xticks(dates[::24],dates[::24].strftime('%Y'))
figure(fig,'22_moyennes_mensuelles')

# %% [markdown]
# Le rapport vaut 0,484 pour le rayonnement thermique pendant la période signalée, contre environ 1 avant et après. Les changements relativement faibles de la température ne suivent pas cette rupture. Les rapports des variables proches de zéro, notamment le ruissellement, sont plus instables. Le signalement de l’ECMWF et la concordance de plusieurs flux motivent le traitement.

# %% [markdown]
# #### 1.2.4 Traitement des cumuls affectés et traçabilité
#
# **Décision.** La solution recommandée par l’[ECMWF](https://confluence.ecmwf.int/pages/viewpage.action?pageId=462911184) est de récupérer les cumuls du produit *Monthly averaged reanalysis by hour of day* à 00 h UTC. Le fichier livré contient le produit affecté. Sans cette deuxième extraction, on remplace seulement les sept cumuls concernés par leur médiane 2015–2020, pour le même bloc et le même mois civil. Une médiane de juillet ne dépend donc ni d’un autre site ni des années futures. On ne multiplie pas arbitrairement les mesures par deux.
#
# Cette estimation restitue une saison habituelle et efface une partie des variations réelles. En **2023, les douze mois de rayonnement sont estimés**. La température cible reste toujours celle du fichier. Plus loin, on mesure séparément les performances concernées et on refait une analyse sans rayonnement.

# %%
temperature_observee = brut['t2m'].copy()
def normale(a):
    return np.stack([np.median(a[base & (dates.month==m)],axis=0) for m in range(1,13)])

# Les correctifs officiels sont facultatifs. On contrôle leur flux et leurs dates.
impute = suspect.copy()
for path in sorted((DATA/'correctifs').glob('*.nc')):
    with Dataset(path) as ds:
        di = dates_nc(ds)
        assert np.allclose(ds['latitude'][:],lat) and np.allclose(ds['longitude'][:],lon)
        assert 'mnth' in ds.history and (di.hour==0).all() and (di.day==1).all()
        ix = dates.get_indexer(di)
        assert (ix>=0).all() and impute[ix].all() and di.is_unique
        for v in cumuls:
            brut[v][ix] = agreger(ds,v)*(1000 if v in ['ro','e','tp'] else 1/86400)
        impute[ix] = False
for v in cumuls:
    brut[v][impute] = normale(brut[v])[dates.month[impute]-1]
assert all(np.isfinite(a).all() for a in brut.values())
print('Mois estimés par variable', impute.sum(), '· valeurs estimées', impute.sum()*N*len(cumuls))
table(pd.DataFrame({'date':dates,'cumuls_estimes':impute}),'04_qualite_mensuelle',False)
assert np.array_equal(temperature_observee,brut['t2m'])

# %% [markdown]
# #### 1.2.5 Dispersion et valeurs extrêmes après agrégation
#
# Sur la période de référence, on compte les observations situées à plus de 1,5 écart interquartile des quartiles. Dans un pays où la pluie est rare sur de vastes zones, cette règle peut signaler de véritables épisodes pluvieux. On conserve ces valeurs. Une transformation logarithmique atténuera l’effet des fortes précipitations et du ruissellement sur les distances.

# %%
ech = pd.DataFrame({v:a[base].ravel() for v,a in brut.items()})
desc = ech.describe(percentiles=[.25,.5,.75]).T.drop(columns='count')
q1,q3 = desc['25%'],desc['75%']
iqr = q3-q1
desc['asymétrie'] = ech.skew()
desc['hors IQR (%)'] = 100*((ech<q1-1.5*iqr)|(ech>q3+1.5*iqr)).mean()
desc['zéros (%)'] = 100*ech.eq(0).mean()
display(desc.round(4))
table(desc,'05_statistiques_reference')
fig,axs = plt.subplots(2,2,figsize=(10,5),layout='constrained')
for ax,v,c in zip(axs.flat,['t2m','str','sp','tp'],[orage,vert,bleu,bleu]):
    ax.hist(ech[v],bins=55,color=c,alpha=.9,log=(v=='tp'))
    ax.set_title(dico.loc[v,'Mesure']+' · '+dico.loc[v,'Analyse'],loc='left',fontsize=11)
    ax.set_ylabel('Effectif' if v!='tp' else 'Effectif (log)')
figure(fig,'02_distributions')

# %% [markdown]
# **Dispersion et valeurs atypiques.** Le trait dans la boîte est la médiane. Les moustaches vont jusqu’aux valeurs observées à moins de 1,5 écart interquartile de la boîte. Les points au-delà restent dans le calcul. Le logarithme de l’effectif rend les queues visibles. Pour comparer les variables sans confondre dispersion et unités, on mesure la largeur de la boîte par rapport à l’étendue et la proportion des valeurs à moins de 1 % de cette étendue de la médiane. Les extrêmes influencent ces deux diagnostics.

# %%
largeur=desc['max']-desc['min']
variabilite=pd.DataFrame({'IQR / étendue (%)':100*iqr/largeur,
    'près médiane (%)':100*(ech.sub(ech.median()).abs()<=.01*largeur).mean(),
    'asymétrie':ech.skew(),'hors moustaches (%)':desc['hors IQR (%)']})
display(variabilite.sort_values('IQR / étendue (%)'))
table(variabilite,'42_dispersion')
fig,axes=plt.subplots(4,3,figsize=(12,10),layout='constrained')
for ax,v in zip(axes.flat,champs):
    u=ech[v].values
    ax.hist(u,bins=70,color=bleu,log=True)
    ax.set_title(v+' · '+dico.loc[v,'Analyse'],loc='left',fontsize=10)
    ax.set_ylim(0.8,2e8)
    bx=ax.inset_axes([0,.76,1,.24])
    bx.boxplot(u,orientation="horizontal",widths=.55,patch_artist=True,
        boxprops=dict(facecolor='#a7dcd2'),flierprops=dict(markersize=1,markeredgecolor=orage,alpha=.3))
    bx.set_xlim(ax.get_xlim())
    bx.set_axis_off()
fig.suptitle('Distribution et boîte à moustaches · effectifs en échelle logarithmique')
figure(fig,'23_boites')

# %% [markdown]
# Le ruissellement concentre ses valeurs près de zéro, avec une longue queue à droite. La pression a un écart-type d’environ 34 hPa pour une moyenne de 952 hPa, soit 3,5 %. Ce rapport ne convient pas aux vents signés ni aux températures en °C. Les deux notions de faible variabilité diffèrent. Une variable concentrée peut rester informative dans des zones humides ou montagneuses.

# %% [markdown]
# La pluie moyenne atteint 0,199 mm/j alors que la médiane vaut seulement 0,026 mm/j. La longue queue droite explique que la règle interquartile signale 14,5 % des observations. Enlever tous ces points modifierait surtout la représentation des zones humides.

# %% [markdown]
# #### 1.2.6 Vérification des contrastes régionaux sur la grille à 0,2°
#
# On distingue trois bandes de latitude pour décrire les contrastes avant le clustering. Les deux limites, 26° et 33° N, sont des repères descriptifs. Les algorithmes ne reçoivent ni la latitude ni le nom de ces zones. Pour les moyennes, on tient compte des aires approximatives des blocs.

# %%
zones = np.select([sites.lat>=33,sites.lat>=26],['Nord','Centre'],default='Sud')
def spatial(a,mask=None):
    if mask is None:
        mask = np.ones(N,dtype=bool)
    return np.average(a[...,mask],axis=-1,weights=poids[mask])

def carte(ax, valeurs, titre, cmap='viridis', mini=None, maxi=None, taille=9):
    ax.set_facecolor('#f3f6f6')
    p = ax.scatter(sites.lon,sites.lat,c=valeurs,cmap=cmap,s=taille,marker='s',
                   edgecolors='none',vmin=mini,vmax=maxi,rasterized=True)
    ax.plot(*bord.T,lw=.65,color=encre)
    ax.set(xlim=(-9.5,12.8),ylim=(18.3,37.9),xticks=[-5,0,5,10],yticks=[20,25,30,35])
    ax.set_aspect(1/np.cos(np.deg2rad(28)))
    ax.tick_params(labelsize=8,length=0)
    ax.set_title(titre,loc='left',fontsize=11)
    return p

T, R = brut['t2m'],brut['str']
fig,axs = plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
for ax,v,titre,cm in zip(axs,['t2m','str','tp'],['Température · °C','Rayonnement net · W/m²',
                         'Précipitations · mm/j'],['YlOrRd','viridis','Blues']):
    p = carte(ax,brut[v][base].mean(0),titre,cm,taille=11)
    fig.colorbar(p,ax=ax,shrink=.8,location='bottom',pad=.035)
fig.suptitle('Moyennes mensuelles de 2015 à 2020  ·  longitude et latitude en degrés',color=encre)
figure(fig,'03_geographie')

# %%
regions = []
fig,axs = plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
for z,c in zip(['Nord','Centre','Sud'],[bleu,vert,orage]):
    masque = zones==z
    cycles = pd.DataFrame({v:spatial(brut[v][base],masque) for v in ['t2m','str','tp']})
    climat = cycles.groupby(dates[base].month).mean()
    regions.append({'Zone':z,'Blocs':sum(masque),**cycles.mean().to_dict(),
        'Amplitude T':np.ptp(climat.t2m), 'r(T, str)':cycles.t2m.corr(cycles['str'])})
    for ax,v in zip(axs,climat):
        ax.plot(climat.index,climat[v],'.-',lw=2,c=c,label=z)
        ax.set_xticks([1,4,7,10],['Jan','Avr','Juil','Oct'])
        ax.set_title(dico.loc[v,'Mesure']+' · '+dico.loc[v,'Analyse'],fontsize=10)
        ax.grid(axis='y',alpha=.2)
axs[0].legend(fontsize=9)
figure(fig,'04_cycles_regionaux')
regional = pd.DataFrame(regions).set_index('Zone')
display(regional)
table(regional,'06_regions')
comparaison_grilles = pd.DataFrame({'T avant (°C)':regions_brutes['T (°C)'],
    'T après (°C)':regional.t2m, 'R avant (W/m²)':regions_brutes['R (W/m²)'],
    'R après (W/m²)':regional['str']})
display(comparaison_grilles.round(3))

# %% [markdown]
# Sur 2015–2020, le nord est en moyenne plus frais de 8,3 °C que le sud et reçoit environ quinze fois plus de précipitations quotidiennes. L’amplitude du cycle de température est maximale dans la bande centrale (24,4 °C). La corrélation entre température et rayonnement thermique net est négative dans les trois bandes. En période chaude, le flux net tend à être plus négatif.

# %% [markdown]
# #### 1.2.7 Dépendances entre mesures et effet du cycle saisonnier
#
# La corrélation de Pearson résume les associations linéaires. Celle de Spearman repose sur les rangs et détecte aussi des relations monotones non linéaires. Un lien élevé ne démontre pas une causalité. Pour distinguer cycle saisonnier et information supplémentaire, on compare aussi les liens avec la cible après retrait de la moyenne du mois et du bloc.

# %%
corr = ech.corr(method='spearman')
table(corr,'07_spearman')
table(ech.corr(),'07_pearson')
fig,ax = plt.subplots(figsize=(8.4,6.3),layout='constrained')
p = ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
for i,j in np.ndindex(corr.shape):
    v = corr.iloc[i,j]
    ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,
            color='white' if abs(v)>.62 else encre)
ax.set(xticks=range(12),xticklabels=champs,yticks=range(12),yticklabels=champs)
ax.set_title('Corrélations de rang · période de référence',loc='left')
fig.colorbar(p,ax=ax,shrink=.77)
figure(fig,'05_correlations')

# %%
def anomalies(a):
    # Les 72 premiers mois couvrent six cycles complets.
    b = a[base].reshape(-1,12,N)
    return (b-b.mean(axis=0)).reshape(-1,N)

liens = pd.DataFrame({v:[np.corrcoef(brut[v][base][:-1].ravel(),T[base][1:].ravel())[0,1],
        np.corrcoef(anomalies(brut[v])[:-1].ravel(),anomalies(T)[1:].ravel())[0,1]]
        for v in meteo},index=['Données brutes','Anomalies locales']).T
display(liens.round(3))
table(liens,'08_liens_mois_suivant')
del ech
gc.collect()
print('Coefficient de Spearman entre évaporation et flux latent',round(corr.loc['e','slhf'],5))

# %% [markdown]
# Le lien de Pearson entre rayonnement thermique et température du mois suivant passe de **−0,846 à −0,070** lorsqu’on retire le cycle propre au bloc. Le rayonnement solaire passe de +0,817 à +0,043. La géographie et le calendrier expliquent donc une grande partie du lien brut. D’où l’intérêt d’une référence saisonnière exigeante dans la partie suivante.

# %% [markdown]
# ### 1.3 Feature Engineering
#
# Nous préparons deux tables à partir des mêmes observations. Dans la première, chaque ligne représente un bloc et un mois de départ. Dans la seconde, elle décrit un bloc pendant une année complète. Les deux tables ne partagent aucune étiquette de classe.

# %% [markdown]
# #### 1.3.1 Données supervisées · associer le mois t à la cible t + 1
#
# À la ligne d’indice *i*, les onze mesures, le mois et l’année décrivent le mois *t*. La cible est la température à 2 m du bloc identique à *t + 1*. L’axe temporel est continu et la position des blocs est fixe. Décaler le tableau sur cet axe conserve aussi le passage de décembre à janvier.
#
# - **2015–2020** sert à l’apprentissage initial et à la préparation des données.
# - **2021–2022** sert à choisir les hyperparamètres et le modèle. La période contient deux cycles et peu de mois affectés.
# - **2023** complète l’historique lors du réajustement final. Cette année entièrement affectée n’arbitre pas seule le choix.
# - **2024–2025** reste réservé au test final. On coupe selon le mois de la cible pour que toutes les observations d’un mois restent ensemble.

# %%
source, cible = dates[:-1], dates[1:]
assert (source+pd.offsets.MonthBegin(1)==cible).all()
appr = cible.year<=2020
val = (cible.year>=2021)&(cible.year<=2022)
avant_test = cible.year<=2023
test = cible.year>=2024
assert cible[appr].max()<cible[val].min() and cible[avant_test].max()<cible[test].min()
Y = T[1:]
assert Y.shape==(len(dates)-1,N) and np.isfinite(Y).all()
print(f'{Y.size:,} couples · première cible {cible[0]:%m/%Y} · dernière cible {cible[-1]:%m/%Y}')

# %% [markdown]
# #### 1.3.2 Trois classes de même largeur et répartition chronologique
#
# Les seuils sont fixés une seule fois à partir des **cibles d’apprentissage de février 2015 à décembre 2020**. Si *a* et *b* sont leurs extrêmes, la largeur est *(b − a)/3*. Une valeur future hors de l’intervalle initial rejoint la classe extrême correspondante. Les bornes intérieures sont incluses à gauche. Les effectifs peuvent donc être différents.

# %%
bornes = np.linspace(float(Y[appr].min()),float(Y[appr].max()),4)
assert np.allclose(np.diff(bornes),np.diff(bornes)[0])
niveaux = ['Froide','Modérée','Chaude']
def classe(a):
    return np.searchsorted(bornes[1:3],a,side='right').astype('int8')
y = classe(Y)
print('Bornes en °C',bornes.round(3),'· largeur',round(bornes[1]-bornes[0],3))
print('Cibles de test hors plage initiale',((Y[test]<bornes[0])|(Y[test]>bornes[-1])).sum())
lignes = []
for nom,m in [('Apprentissage',appr),('Validation',val),('Ajout 2023',cible.year==2023),('Test',test)]:
    lignes.append([nom,str(cible[m][0].date()),str(cible[m][-1].date()),m.sum(),y[m].size,
                   *np.bincount(y[m].ravel(),minlength=3)])
split = pd.DataFrame(lignes,columns=['Étape','Début','Fin','Mois','Total',*niveaux]).set_index('Étape')
display(split)
display((100*split[niveaux].div(split.Total,axis=0)).round(2))
table(split,'09_decoupage')
idx = source.get_loc('2020-12-01')
display(pd.DataFrame({'Bloc':[0,1,2],'Observé en':source[idx],'T courante':T[idx,:3],
    'Cible en':cible[idx],'T suivante':Y[idx,:3],'Classe':np.array(niveaux)[y[idx,:3]]}))

# %%
fig,axs = plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
for j,nom in enumerate(niveaux):
    axs[0].hist(Y[appr][y[appr]==j],bins=25,color=palette[j],label=nom)
    axs[1].plot(range(1,13),[100*(y[appr&(cible.month==m)]==j).mean() for m in range(1,13)],
                'o-',c=palette[j],label=nom,lw=2,ms=4)
for b in bornes[1:-1]:
    axs[0].axvline(b,c=encre,lw=.7,ls='--')
axs[0].set(xlabel='Température cible (°C)',ylabel='Effectif')
axs[0].set_title('Trois intervalles de même largeur',loc='left')
axs[1].set(xticks=range(1,13),xticklabels=mois_fr,ylabel='Part des blocs (%)',ylim=(-2,102))
axs[1].tick_params(axis='x',labelrotation=45)
axs[1].set_title('Classes selon le mois cible · apprentissage',loc='left')
axs[0].legend(fontsize=8)
figure(fig,'06_classes')

# %% [markdown]
# Les seuils intérieurs valent environ **14,25 °C et 27,65 °C**. La classe froide ne représente que 17,94 % de l’apprentissage, malgré les largeurs identiques. Une méthode qui l’ignore peut conserver une accuracy élevée. Les mois proches du changement de saison sont aussi ceux où plusieurs classes se partagent le pays.

# %% [markdown]
# #### 1.3.3 Les treize entrées, la standardisation et le tirage mensuel
#
# On garde exactement les **onze variables météorologiques imposées, le mois et l’année de départ**. Deux variables presque redondantes, évaporation et flux latent, risquent de donner trop de poids au même phénomène pour KNN. On conserve les deux pour la comparaison principale. Un essai complémentaire sur validation examinera le calendrier cyclique et la vitesse du vent.
#
# Les distances ne doivent pas être dominées par l’unité de mesure. Pour `ro` et `tp`, on applique log(1 + x), qui accepte zéro. Le centrage et la réduction sont estimés sur le passé de chaque expérience. Les arbres n’en ont pas besoin, mais la même matrice permet de comparer les méthodes. La température courante intervient uniquement dans les prévisions de référence qui l’autorisent.
#
# **Coût de calcul.** La comparaison principale tire 600 blocs par mois sans remise. Le SVM utilise un sous-échantillon stratifié de 180 blocs par mois en moyenne, avant rééquilibrage. Les expériences répétées de la section 2.3 utilisent des tirages plus petits. Le test conserve les 130 128 observations et leurs fréquences naturelles.

# %%
features = meteo+['mois','année']
def entrees(indices, extra=False):
    x = np.column_stack([brut[v].ravel()[indices] for v in meteo])
    t = dates[indices//N]
    x = np.column_stack([x,t.month,t.year]).astype('float64')
    for v in ['ro','tp']:
        j = features.index(v)
        x[:,j] = np.log1p(x[:,j])
    if extra:
        angle = 2*np.pi*(t.month-1)/12
        x = np.c_[x,np.sin(angle),np.cos(angle),np.hypot(x[:,7],x[:,8])]
    return x
exemple_ids = np.array([idx*N,idx*N+1,idx*N+2])
exemple = pd.DataFrame(entrees(exemple_ids),columns=features)
exemple['T à t+1 (°C)'] = Y.ravel()[exemple_ids]
exemple['Classe à t+1'] = np.array(niveaux)[y.ravel()[exemple_ids]]
display(exemple.T)
print('Les deux dernières lignes sont les cibles. Les 13 précédentes constituent X.')

# %%
def tirage(masque,n):
    gen = np.random.default_rng(SEED)
    return np.array([t*N+gen.choice(N,n,replace=False) for t in np.flatnonzero(masque)])

def preparer(masque,extra=False):
    ids = tirage(masque,600)
    xx = entrees(ids.ravel(),extra)
    std = StandardScaler().fit(xx)
    return std, std.transform(xx), y.ravel()[ids.ravel()], ids

std0,X0,y0,id0 = preparer(appr)
idv = tirage(val,600).ravel()
Xv,yv = std0.transform(entrees(idv)),y.ravel()[idv]
assert X0.shape[1]==13 and not np.intersect1d(idv,id0).size
print('Apprentissage',X0.shape,'· validation',Xv.shape)
print('Classes du tirage (%)',np.round(100*np.bincount(y0)/len(y0),2))

# %% [markdown]
# #### 1.3.4 Données non supervisées · douze températures et douze rayonnements
#
# Nous reprenons pour chaque bloc les mesures de janvier à décembre. Les 24 colonnes conservent la saisonnalité. On vérifie la correspondance des mois sur l’ensemble de la grille. Les étiquettes de température du mois suivant ne sont jamais utilisées ici.

# %%
annees = np.array([a for a in np.unique(dates.year) if (dates.year==a).sum()==12])
complet = np.isin(dates.year,annees)
def annuel(a):
    return a[complet].reshape(len(annees),12,N).transpose(0,2,1).astype(float)
tm,rm = annuel(T),annuel(R)
assert np.array_equal(tm.transpose(0,2,1).reshape(-1,N),T)
assert np.array_equal(rm.transpose(0,2,1).reshape(-1,N),R)
display(pd.DataFrame({'T du bloc 0 (°C)':tm[0,0], 'R du bloc 0 (W/m²)':rm[0,0]},
                     index=mois_fr).T.round(2))

# %% [markdown]
# #### 1.3.5 Moyennes, anomalies et tendances locales sur la décennie
#
# Pour chaque grandeur, nous ajoutons la moyenne sur douze mois, l’écart à la moyenne locale de 2015–2020 et la pente linéaire sur onze ans multipliée par dix. Une ligne contient ainsi 24 valeurs mensuelles et 6 indicateurs dérivés. La pente se répète pour chaque lieu. Elle décrit rétrospectivement toute la période et reste exclue des entrées supervisées. Le contrôle de la section 3.5 mesure l’effet du retrait des six indicateurs.

# %%
ta,ra = tm.mean(2),rm.mean(2)
def pente(a,ans=annees):
    x = ans-ans.mean()
    return 10*(x@a)/(x@x)

def derives(a):
    anomalie = a-a[annees<=2020].mean(0)
    tendance = np.broadcast_to(pente(a),a.shape)
    return np.stack([a,anomalie,tendance],axis=2)

profils = np.concatenate([tm,rm,derives(ta),derives(ra)],axis=2)
colonnes = [f'{v}_{m:02d}' for v in ['T','R'] for m in range(1,13)]
colonnes += [f'{v}_{s}' for v in ['T','R'] for s in ['moy','anomalie','pente_10ans']]
index_an = pd.MultiIndex.from_product([annees,sites.index],names=['année','bloc'])
profil_df = pd.DataFrame(profils.reshape(-1,30),index=index_an,columns=colonnes)
nb_est = impute[complet].reshape(-1,12).sum(1)
profil_df['mois_R_estimés'] = np.repeat(nb_est,N)
assert profil_df.index.is_unique and np.isfinite(profils).all()
assert np.allclose(tm[0,0],T[:12,0])
print('Forme (années, blocs, mesures)',profils.shape)
display(profil_df.iloc[[0,-N], [0,6,12,18,24,25,26,27,28,29,30]].T)
profil_df.to_csv(OUT/'22_profils_annuels.csv.gz',float_format='%.6f',
                 compression={'method':'gzip','compresslevel':1})
del profil_df

# %% [markdown]
# #### 1.3.6 Vérification des tendances à l’échelle du pays
#
# La pente des températures est estimée sur onze moyennes. Pour le rayonnement, on calcule aussi la pente en excluant les années partiellement ou entièrement estimées. On regarde ensuite l’effet du retrait d’une année à la fois sur la pente de température. Cette plage de sensibilité n’est pas un intervalle de confiance.

# %%
national = pd.DataFrame({'T (°C)':spatial(ta),'R (W/m²)':spatial(ra),
                         'Mois R estimés':nb_est},index=annees)
national['Anomalie T'] = national['T (°C)']-national.loc[:2020,'T (°C)'].mean()
display(national.round(2))
table(national,'23_evolution_nationale')
t_nat,r_nat = spatial(ta),spatial(ra)
sain = nb_est==0
sans_un = [pente(t_nat[annees!=a],annees[annees!=a]) for a in annees]
print('Pente T en °C/décennie',round(pente(t_nat),3),'· sans une année',
      np.round([min(sans_un),max(sans_un)],3))
print('Pente R en W/m²/décennie, toutes années puis années intactes',
      np.round([pente(r_nat),pente(r_nat[sain],annees[sain])],3))
fig,axs = plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
for ax,a,unite,c in zip(axs,[t_nat,r_nat],['Température (°C)','Rayonnement (W/m²)'],[orage,vert]):
    ax.plot(annees,a,'o-',color=c,ms=5)
    ax.plot(annees,np.polyval(np.polyfit(annees,a,1),annees),ls='--',c=encre,lw=1.2)
    ax.set_title(unite,loc='left')
    ax.set_xticks(annees[::2])
    ax.grid(axis='y',alpha=.2)
axs[1].scatter(annees[~sain],r_nat[~sain],s=95,facecolors='none',edgecolors=orage,
               lw=1.5,label='Au moins un mois estimé')
axs[1].legend(fontsize=8)
figure(fig,'11_tendances')

# %% [markdown]
# Le niveau national passe de 23,22 °C en 2015 à 24,15 °C en 2025. La valeur la plus élevée est celle de 2024 (24,70 °C). La différence entre les extrémités (+0,93 °C) et la pente (+1,06 °C par décennie) diffèrent car la droite utilise les onze années. En retirant une année, la pente varie de +0,88 à +1,30. Cette série courte décrit la période étudiée et ne permet ni attribution causale ni extrapolation sur plusieurs décennies.

# %% [markdown]
# **Bilan de l’étape 1.** Les 710 282 couples bloc-mois permettent de prévoir une classe à un mois. Les 59 642 profils bloc-année servent au clustering. Les deux traitements utilisent les mêmes 5 422 emplacements. Seuls les modèles supervisés reçoivent le mois et l’année en entrée.

# %% [markdown]
# ## 2. Step 2 — Supervised Machine Learning Algorithms
#
# On compare d’abord les trois classifieurs de base, puis les deux votes et AdaBoost. Le choix des hyperparamètres et du modèle se fait sur la validation chronologique de 2021–2022. Les scores de 2024–2025 ne sont calculés qu’après ce choix.

# %% [markdown]
# ### 2.1 Modèles de base · KNN, SVM et Random Forest

# %% [markdown]
# #### 2.1.1 K-Nearest Neighbors (KNN)
#
# Pour chaque observation à prévoir, les voisins les plus proches votent pour une classe. Un petit voisinage réagit davantage aux particularités locales. Un voisinage large lisse la frontière. On teste aussi un vote pondéré par l’inverse de la distance.

# %%
grille = {'KNN':[(9,'uniform'),(35,'uniform'),(75,'distance')]}

def entrainer_knn(p,x,target):
    k,w = p
    modele = KNeighborsClassifier(n_neighbors=k,weights=w,algorithm='kd_tree',n_jobs=2)
    return modele.fit(x,target)

# %% [markdown]
# #### 2.1.2 Support Vector Machine (SVM) à noyau gaussien
#
# La pénalité C règle le coût des erreurs d’apprentissage. Le paramètre gamma détermine jusqu’où s’étend l’influence d’une observation. On réserve les douze derniers mois du tirage d’apprentissage à la calibration sigmoïde des probabilités nécessaires au vote souple. Les mois antérieurs servent à ajuster le noyau.

# %%
grille['SVM'] = [(1,.05),(8,.05),(8,.15)]

def entrainer_svm(p,x,target,calibration):
    xc,yc = calibration
    svm = SVC(kernel='rbf',C=p[0],gamma=p[1],cache_size=128)
    svm.fit(x,target)
    modele = CalibratedClassifierCV(FrozenEstimator(svm),method='sigmoid')
    return modele.fit(xc,yc)

# %% [markdown]
# #### 2.1.3 Random Forest · forêt aléatoire
#
# On entraîne 120 arbres sur des tirages différents. La forêt moyenne leurs probabilités. Les trois essais font varier la profondeur, le nombre minimal d’exemples par feuille et la pondération des classes. La dernière option donne plus de poids aux cas froids, moins nombreux.

# %%
grille['Forêt'] = [(12,6,None),(None,3,None),(None,3,'balanced')]

def entrainer_foret(p,x,target):
    prof,feuille,poids_classe = p
    modele = RandomForestClassifier(n_estimators=120,max_depth=prof,
        min_samples_leaf=feuille,class_weight=poids_classe,random_state=SEED,n_jobs=2)
    return modele.fit(x,target)

# %% [markdown]
# ### 2.2 Ensemble Learning Algorithms

# %% [markdown]
# #### 2.2.1 Soft Voting · vote souple
#
# Pour chaque classe, on moyenne les probabilités prédites par KNN, SVM et Random Forest. Les trois modèles ont des poids égaux. La plus forte probabilité moyenne détermine la classe.

# %%
votants = ['KNN','SVM','Forêt']

def vote_souple(probas):
    moyenne = np.mean([probas[n] for n in votants],axis=0)
    assert np.allclose(moyenne.sum(axis=1),1)
    return moyenne.argmax(axis=1)

# %% [markdown]
# #### 2.2.2 Hard Voting · vote dur
#
# Chaque modèle apporte une voix à sa classe favorite. Si les trois modèles choisissent des classes différentes, on retient la classe médiane, modérée. Cette règle minimise la somme des distances aux trois rangs votés.

# %%
def vote_dur(pred):
    votes = np.stack([pred[n] for n in votants])
    comptes = np.stack([(votes==j).sum(0) for j in range(3)])
    return np.where(comptes.max(0)==1,1,comptes.argmax(0))

def predictions(probas):
    pred = {n:p.argmax(axis=1) for n,p in probas.items()}
    pred['Vote dur'] = vote_dur(pred)
    pred['Vote souple'] = vote_souple(probas)
    return pred

# %% [markdown]
# #### 2.2.3 AdaBoost · correction progressive des erreurs
#
# AdaBoost construit les arbres successivement et réévalue le poids des observations mal classées. On compare trois combinaisons de profondeur, nombre d’arbres et taux d’apprentissage. AdaBoost est évalué séparément des deux votes.

# %%
grille['AdaBoost'] = [(1,50,.7),(2,60,.6),(3,70,.5)]

def entrainer_adaboost(p,x,target):
    prof,n,taux = p
    modele = AdaBoostClassifier(DecisionTreeClassifier(max_depth=prof),
             n_estimators=n,learning_rate=taux,random_state=SEED)
    return modele.fit(x,target)

# %% [markdown]
# ### 2.3 Évaluation et comparaison des six modèles

# %% [markdown]
# #### 2.3.1 Rééquilibrage partiel des classes
#
# La classe froide représente environ 18 % de l’apprentissage. Comparons quatre stratégies sur les **mêmes lignes de validation**, à paramètres fixes. On retire au hasard 20 % des exemples modérés, ou on duplique 20 % des exemples froids, ou on combine les deux opérations. Le taux porte sur chaque classe concernée. La classe chaude reste intacte. Ce compromis limite la perte d’information et évite d’inventer des états météorologiques. La duplication peut toutefois rendre les voisins trop semblables.
#
# Pour réduire le coût, les six méthodes partagent un tirage de 80 blocs par mois en moyenne, stratifié par année, mois et classe. La dernière année sert uniquement à calibrer le SVM sur des fréquences naturelles. Le centrage du SVM est recalculé avant calibration. Les votes réutilisent les trois prédicteurs de base. On répète cinq fois, avec des graines différentes. On fixe ensuite une politique commune en maximisant le F1 macro moyen des six méthodes parmi les trois interventions imposées. On garde le témoin sans correction pour quantifier le coût éventuel de ce choix. Cette moyenne accorde un poids indirect aux membres des votes.

# %%
entraineurs = {'KNN':entrainer_knn,'SVM':entrainer_svm,
               'Forêt':entrainer_foret,'AdaBoost':entrainer_adaboost}
politiques=['Témoin','Sous','Sur','Mixte']
graines=[42,107,233,419,631]
def stratif(ids,n,seed):
    # Tirage proportionnel dans chaque couple (mois daté, classe).
    labels=3*(ids//N)+y.ravel()[ids]
    sel,_=next(StratifiedShuffleSplit(n_splits=1,train_size=n,random_state=seed).split(ids,labels))
    return np.sort(ids[sel])

def modifier(z,mode,seed):
    rng=np.random.default_rng(seed)
    froid,modere=[np.flatnonzero(z==j) for j in (0,1)]
    retrait=rng.choice(modere,round(.20*len(modere)),replace=False)
    ajout=rng.choice(froid,round(.20*len(froid)),replace=True)
    idx=np.arange(len(z))
    if mode in ('Sous','Mixte'): idx=np.delete(idx,retrait)
    if mode in ('Sur','Mixte'): idx=np.r_[idx,ajout]
    avant,apres=np.bincount(z),np.bincount(z[idx])
    assert apres[2]==avant[2]
    return idx,dict(zip(['n initial','retirés','ajoutés',*niveaux,'n final'],
                         [len(z),avant[1]-apres[1],apres[0]-avant[0],*apres,len(idx)]))

def scores(vrai,p):
    prec,rec,f1,effectif=mt.precision_recall_fscore_support(vrai,p,labels=[0,1,2],zero_division=0)
    d={'F1 macro':f1.mean(),'Accuracy':np.mean(vrai==p),'Rappel macro':rec.mean(),
       'Précision macro':prec.mean(),'F1 pondéré':np.average(f1,weights=effectif),
       'Kappa':mt.cohen_kappa_score(vrai,p),'MCC':mt.matthews_corrcoef(vrai,p),
       'Écart moyen':np.abs(vrai-p).mean(),'Froid ↔ chaud':int((np.abs(vrai-p)==2).sum())}
    for j,label in enumerate(niveaux):
        d.update({m+' '+label:v[j] for m,v in [('P',prec),('R',rec),('F1',f1)]})
    return d

def lot(ids,seed,mode,svm=False,extra=False):
    ids=np.sort(ids.ravel())
    cal=None
    if svm:
        debut=ids[-1]//N-11
        ic=ids[ids//N>=debut]
        ids=ids[ids//N<debut]
        assert ids.max()//N<ic.min()//N and len(np.unique(ic//N))==12
    assert (ids//N).max()<np.flatnonzero(test).min()
    sc=StandardScaler().fit(entrees(ids,extra))
    if svm: cal=(sc.transform(entrees(ic,extra)),y.ravel()[ic])
    z=y.ravel()[ids]
    idx,compte=modifier(z,mode,seed)
    return sc,sc.transform(entrees(ids[idx],extra)),z[idx],cal,compte

def fit_lot(nom,param,data):
    sc,x,z,cal,_=data
    if nom=='SVM': return entrainer_svm(param,x,z,cal)
    return entraineurs[nom](param,x,z)

def evaluer(nom,param,data,xe):
    debut=time.perf_counter()
    modele=fit_lot(nom,param,data)
    proba=modele.predict_proba(data[0].transform(xe))
    return proba,time.perf_counter()-debut

def synthese_tp(d,cles):
    colonnes=list(scores(yv,yv))
    if 'secondes' in d: colonnes+=['secondes']
    g=d.groupby(cles,sort=False)[colonnes]
    return g.mean().map(lambda x:f'{x:.4f}')+' ± '+g.std().map(lambda x:f'{x:.4f}')

pool=np.flatnonzero(np.repeat(appr,N))
sous_jeux={g0:stratif(pool,80*appr.sum(),g0) for g0 in graines}
assert all(not np.intersect1d(ix,idv).size for ix in sous_jeux.values())
# Tirage de validation uniforme par mois, indépendant des classes.
iv=tirage(val,150).ravel()
x_eval,z_eval=entrees(iv),y.ravel()[iv]
fixes={nom:liste[1] for nom,liste in grille.items()}
print('Paramètres fixes',fixes)
print('Validation rapide',len(iv),'· validation finale',len(idv))

# %%
def comparer_politique():
    lignes,volumes=[],[]
    for seed,ids in sous_jeux.items():
        for mode in politiques:
            paquets={b:lot(ids,seed,mode,b) for b in [False,True]}
            for b,d in paquets.items():
                volumes.append({'graine':seed,'politique':mode,'base':'SVM' if b else 'Autres',**d[-1]})
            probas={n:evaluer(n,p,paquets[n=='SVM'],x_eval)[0] for n,p in fixes.items()}
            for nom,p in predictions(probas).items():
                lignes.append({'graine':seed,'politique':mode,'modèle':nom,**scores(z_eval,p)})
    return pd.DataFrame(lignes),pd.DataFrame(volumes)
reeq,volumes=comparer_politique()
ordre=reeq.groupby('politique')['F1 macro'].mean().sort_values(ascending=False)
politique=ordre.drop('Témoin').idxmax()
res_reeq=synthese_tp(reeq,['modèle','politique']).sort_index()
display(volumes[volumes.graine==42])
display(res_reeq.iloc[:,:9])
display(res_reeq.iloc[:,9:])
display(ordre)
print('Politique fixée pour la suite',politique)
table(reeq,'43_reequilibrage',False)
table(volumes,'44_effectifs',False)
table(res_reeq,'45_reequilibrage_moyenne_ecart_type')
fig,axs=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
for ax,col in zip(axs,['F1 macro','R Froide','P Froide']):
    a=reeq.pivot_table(index='modèle',columns='politique',values=col)[politiques]
    diff=100*a.sub(a['Témoin'],axis=0).iloc[:,1:]
    limite=max(.01,np.abs(diff.to_numpy()).max())
    ax.imshow(diff,cmap='BrBG',vmin=-limite,vmax=limite,aspect='auto')
    for (i,j),v in np.ndenumerate(diff.to_numpy()):
        ax.text(j,i,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.6*limite else encre)
    ax.set_xticks(range(3),diff.columns)
    ax.set_yticks(range(6),diff.index)
    ax.set_title(col)
fig.suptitle('Écart au témoin en points · moyenne des cinq tirages')
figure(fig,'24_reequilibrage')

# %% [markdown]
# **Choix du suréchantillonnage aléatoire.** La duplication de 20 % des cas froids ajoute 204 lignes à notre premier échantillon de 5 680 lignes, soit 3,6 % de sa taille. Pour la comparaison symétrique, retirer 20 % des cas modérés supprime 485 lignes. Les effectifs du SVM sont différents, car la calibration précède ces opérations dans le découpage.
#
# Parmi les trois corrections, la duplication donne le meilleur F1 macro moyen (0,8224), devant le retrait (0,8215) et leur combinaison (0,8178). Le témoin atteint 0,8228. **Le rééquilibrage ne procure donc pas de gain global démontré.** On privilégie ici la détection du froid. Le rappel moyen de la classe froide passe de 86,92 % à 89,10 %, sa précision de 69,05 % à 67,67 %. Le suréchantillonnage convient mieux à KNN que la combinaison, qui lui fait perdre 1,07 point de F1 macro. AdaBoost profite davantage du retrait.
#
# Les colonnes P et R indiquent la précision et le rappel par classe. Un écart moyen plus petit signale des erreurs moins éloignées de la classe réelle. Les tableaux 43 à 45 conservent aussi les valeurs individuelles qui permettent de refaire ces comparaisons.

# %% [markdown]
# #### 2.3.2 Optimisation bayésienne répétée de KNN et SVM
#
# Un réglage exhaustif sur tous les blocs serait coûteux. On conserve les trois configurations initiales de chaque modèle et on explore cinq autres points par tirage. Un processus gaussien à noyau de Matérn estime la moyenne μ et l’incertitude σ du F1 macro. L’amélioration espérée vaut **(μ − b) Φ(z) + σ φ(z)** avec z = (μ − b) / σ et b le meilleur score observé augmenté de 0,001. Φ et φ désignent la fonction de répartition et la densité de la normale centrée réduite. Ce critère peut favoriser une zone encore incertaine.
#
# Chaque recherche repart de zéro. Les essais communs permettent de comparer les tirages à paramètres identiques. On réévalue aussi chaque gagnant sur les quatre autres tirages si nécessaire, puis on retient le meilleur F1 moyen parmi ces finalistes. Les moyennes ± écarts-types portent sur les cinq tirages d’apprentissage indépendants, avec la même validation de 3 600 observations. Elles mesurent la sensibilité au tirage, pas l’incertitude sur une nouvelle année.

# %%
domaines={
  'KNN':[(k,w) for k in [3,5,9,13,19,25,35,45,55,65,75,95,125,155,195]
         for w in ['uniform','distance']],
  'SVM':[(c,gamma) for c in [.25,1,2,4,8,16,32,64]
         for gamma in [.005,.01,.025,.05,.1,.15,.25]]}

def optimiser(nom):
    candidats=domaines[nom]
    coords=np.array([[np.log(p[0]),float(p[1]=='distance') if nom=='KNN'
                      else np.log(p[1])] for p in candidats])
    coords=(coords-coords.min(0))/np.ptp(coords,axis=0)
    lots={seed:lot(ids,seed,politique,nom=='SVM') for seed,ids in sous_jeux.items()}
    cache={}
    def calcul(seed,i,phase,rang,ei):
        if (seed,i) not in cache:
            prob,dt=evaluer(nom,candidats[i],lots[seed],x_eval)
            cache[seed,i]={'modèle':nom,'graine':seed,'phase':phase,'tour':rang,
                'paramètres':str(candidats[i]),'EI':ei,'secondes':dt,
                **scores(z_eval,prob.argmax(1))}
        return cache[seed,i]

    gagnants=[]
    for seed in graines:
        vus,notes=[],[]
        for t in range(8):
            if t<3:
                i=candidats.index(grille[nom][t])
                ei=np.nan
            else:
                gp=GaussianProcessRegressor(kernel=Matern(length_scale=.35,nu=2.5),
                        optimizer=None,alpha=.01,normalize_y=True)
                gp.fit(coords[vus],notes)
                mu,sigma=gp.predict(coords,return_std=True)
                gain=mu-max(notes)-.001
                u=gain/np.maximum(sigma,1e-12)
                acq=gain*norm.cdf(u)+sigma*norm.pdf(u)
                acq[vus]=-np.inf
                i=int(acq.argmax())
                ei=acq[i]
            assert i not in vus
            vus.append(i)
            notes.append(calcul(seed,i,'Initial' if t<3 else 'Bayes',t+1,ei)['F1 macro'])
        gagnants.append(vus[np.argmax(notes)])
    finalistes=sorted(set(gagnants))
    confirmation=[calcul(seed,i,'Confirmation',0,np.nan) for i in finalistes for seed in graines]
    vainqueur=max(finalistes,key=lambda i:np.mean([cache[seed,i]['F1 macro'] for seed in graines]))
    return candidats[vainqueur],list(cache.values()),confirmation

choix,journal,finalistes={},[],[]
for nom in domaines:
    choix[nom],trace,final=optimiser(nom)
    journal.extend(trace)
    finalistes.extend(final)
trace_bo=pd.DataFrame(journal)
final_bo=pd.DataFrame(finalistes)
resume_bo=synthese_tp(final_bo,['modèle','paramètres'])
table(trace_bo,'46_bayes_essais',False)
table(resume_bo,'47_bayes_finalistes')
display(resume_bo.iloc[:,:9])
display(resume_bo.iloc[:,9:])
print(choix)

# %%
recherches=trace_bo[trace_bo.tour>0].copy()
recherches['maximum']=recherches.groupby(['modèle','graine'])['F1 macro'].cummax()
meilleurs=recherches.loc[recherches.groupby(['modèle','graine'])['F1 macro'].idxmax()]
stats_max=synthese_tp(meilleurs,['modèle'])
display(stats_max.T)
table(stats_max,'48_meilleurs_par_tirage')
fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
for nom,ax in zip(domaines,axes):
    part=recherches[recherches.modèle==nom]
    courbes=part.pivot(index='tour',columns='graine',values='maximum')
    ax.plot(courbes,color=bleu,alpha=.3)
    ax.plot(courbes.mean(axis=1),'o-',color=vert,label='Moyenne')
    ax.axvline(3.5,ls='--',color=orage)
    ax.set(xlabel='Essai',ylabel='Meilleur F1 macro atteint',xticks=range(1,9))
    ax.set_title(nom+' · 3 initiaux puis 5 guidés')
    ax.legend(loc='lower right')
    print(nom,'· gain moyen depuis le 3e essai',round((courbes.loc[8]-courbes.loc[3]).mean(),5),
          '· coût total des ajustements et prévisions (s)',round(trace_bo.loc[trace_bo.modèle==nom,'secondes'].sum(),2))
figure(fig,'25_optimisation')

# %% [markdown]
# **Coût et gain observés.** Sur les mêmes cinq tirages, les propositions guidées font progresser le meilleur F1 de 0,0027 en moyenne pour KNN et de 0,0738 pour le SVM par rapport aux trois points initiaux. Les confirmations portent le coût à 58 évaluations au lieu de 150 pour la grille KNN complète et à 44 au lieu de 280 pour le SVM. On économise des ajustements, sans garantie de trouver l’optimum de toute la grille.
#
# Le choix commun aux cinq répétitions est **KNN à 25 voisins pondérés par l’inverse de la distance** (0,8169 ± 0,0070) et **SVM avec C = 0,25 et γ = 0,01** (0,8374 ± 0,0051). Le SVM favorise une décision plus lisse que les trois réglages de départ. La moyenne des gagnants individuels peut être plus optimiste que celle d’un réglage fixe réévalué sur tous les tirages.

# %% [markdown]
# #### 2.3.3 Réglage des arbres et validation commune
#
# La forêt et AdaBoost n’ont que trois options chacun. Tester ces six configurations coûte moins que multiplier les recherches. On garde le même rééquilibrage. Les deux configurations issues des recherches bayésiennes sont réentraînées sur des échantillons plus larges. Les six modèles sont comparés sur les mêmes 14 400 observations. Le test reste réservé à l’évaluation finale.

# %%
def lots_finaux(ids):
    petit=stratif(ids.ravel(),180*len(ids),SEED)
    return {False:lot(ids,SEED,politique),True:lot(petit,SEED,politique,True)}

def regler(ids):
    lots=lots_finaux(ids)
    lignes,pv=[],{}
    for nom in grille:
        top=-1
        options=[choix[nom]] if nom in domaines else grille[nom]
        for param in options:
            pr,dt=evaluer(nom,param,lots[nom=='SVM'],entrees(idv))
            b=scores(yv,pr.argmax(1))
            lignes.append({'Modèle':nom,'Paramètres':str(param),**b,'secondes':dt})
            if b['F1 macro']>top:
                top,choix[nom],pv[nom]=b['F1 macro'],param,pr
    return pd.DataFrame(lignes),pv

essais,pv=regler(id0)
display(essais)
table(essais,'10_validation_parametres',False)
print(choix)

# %% [markdown]
# #### 2.3.4 Prévisions de référence et choix avant le test
#
# On fixe ici le modèle retenu, avant de calculer les scores du test. On compare aussi trois prévisions simples. La première prédit la classe majoritaire d’apprentissage. La deuxième conserve la classe du mois courant. La troisième classe la température moyenne historique du **même bloc pour le mois à prévoir**. Cette dernière dispose d’un historique local de températures, information absente des treize entrées imposées.

# %%
def references(masque,ids):
    mois_cibles = cible[ids//N].month
    hist = np.stack([Y[masque & (cible.month==m)].mean(0) for m in range(1,13)])
    return {'Majorité':np.full(len(ids),np.bincount(y[masque].ravel()).argmax()),
            'Persistance':classe(T.ravel()[ids]),
            'Climatologie locale':classe(hist[mois_cibles-1,ids%N])}

predv = predictions(pv)
bilan_v = pd.DataFrame({n:scores(yv,p) for n,p in
           {**predv,**references(appr,idv)}.items()}).T
elu = bilan_v.loc[list(predv),'F1 macro'].idxmax()
print('Méthode retenue parmi les six',elu)
display(bilan_v.sort_values('F1 macro',ascending=False))
table(bilan_v,'11_choix_validation')

# %% [markdown]
# **Essai complémentaire.** Pour représenter la proximité entre décembre et janvier, on ajoute le sinus et le cosinus du mois ainsi que la norme du vent. Le modèle, les dates et les tirages de la forêt restent identiques. Ce contrôle porte uniquement sur la validation. Le classement principal reste établi avec les treize variables demandées.

# %%
extra=lot(id0,SEED,politique,extra=True)
avec,_=evaluer('Forêt',choix['Forêt'],extra,entrees(idv,extra=True))
ablation=pd.DataFrame([scores(yv,predv['Forêt']),scores(yv,avec.argmax(1))],
                        index=['13 entrées','13 + cycle et vent'])
display(ablation)
table(ablation,'12_variables_supplementaires')
del extra

# %% [markdown]
# La forêt pondérée avec 120 arbres et au moins trois observations par feuille atteint le meilleur F1 macro de validation (0,8742). La pondération se calcule sur les fréquences **après** duplication. Le modèle sans cette pondération donne 0,8734. Le contrôle avec le mois cyclique et la vitesse du vent donne 0,8726. On conserve les treize entrées imposées. Les votes ont des poids égaux.
#
# Les résultats de test de la version initiale étaient déjà connus. Dans cette révision, ni les prédictions ni les étiquettes de test ne pilotent le rééquilibrage, le réglage ou le choix du modèle. La période 2024–2025 reste une évaluation rétrospective sur le même territoire. Une nouvelle période indépendante serait nécessaire pour une confirmation prospective.

# %% [markdown]
# #### 2.3.5 Réajustement et test chronologique sur toute la grille
#
# On réestime le centrage, la réduction et les quatre modèles de base avec les observations disponibles jusqu’à décembre 2023. On garde les seuils, les paramètres et la règle de choix. Le modèle reste ensuite fixe. Chaque mois de test apporte ses mesures de départ. Il s’agit donc d’une suite de prévisions à un mois, **pas d’une prévision de deux années faite en une seule fois**.
#
# L’accuracy compte la part de classes exactes. La précision répond à « sur les alertes émises, lesquelles étaient justes ? », le rappel à « sur les cas réels, lesquels a-t-on trouvés ? ». Le F1 combine les deux. Le kappa mesure l’accord au-delà de celui attendu d’après les fréquences marginales. On compte aussi séparément les confusions entre les classes extrêmes.

# %%
std,Xf,yf,idf = preparer(avant_test)
idt=np.flatnonzero(np.repeat(test,N))
Xt,yt=std.transform(entrees(idt)),y.ravel()[idt]
assert Xt.shape==(test.sum()*N,13) and not np.intersect1d(idf,idt).size
def tester():
    ps,frais,modeles,scalers,bases={},{},{},{},[]
    lots=lots_finaux(idf)
    xe=entrees(idt)
    for nom,param in choix.items():
        d=lots[nom=='SVM']
        scalers[nom]=d[0]
        bases.append({'Modèle':nom,**d[-1]})
        t0=time.perf_counter()
        m=fit_lot(nom,param,d)
        t1=time.perf_counter()
        ps[nom]=m.predict_proba(d[0].transform(xe))
        frais[nom]=[t1-t0,time.perf_counter()-t1]
        modeles[nom]=m
    effectifs=pd.DataFrame(bases)
    display(effectifs)
    table(effectifs,'49_effectifs_finaux',False)
    cout=pd.DataFrame.from_dict(frais,orient='index',columns=['Apprentissage (s)','Prévision (s)'])
    return ps,modeles,scalers,cout.rename_axis('Modèle').reset_index()
pt,modeles,scalers,cout=tester()
pred=predictions(pt)
refs=references(avant_test,idt)
display(cout.round(2))
table(cout,'13_temps',False)
print('Blocs-mois testés',len(yt),'· années des cibles',cible[test].year.unique().tolist())

# %% [markdown]
# #### 2.3.6 Scores globaux, résultats par classe et matrices de confusion
#
# Le tableau inclut le F1 pondéré par les effectifs et le coefficient de corrélation de Matthews (MCC). Celui-ci tient compte de l’ensemble de la matrice de confusion. L’écart moyen mesure le nombre moyen de classes qui séparent la prévision de la vérité. Le fichier des prédictions donne chaque résultat par date et par bloc.

# %%
def bilan(p):
    return dict(list(scores(yt,p).items())[:9])

tous = {**pred,**refs}
comparaison = pd.DataFrame({n:bilan(p) for n,p in tous.items()}).T.sort_values('F1 macro',ascending=False)
comparaison['Froid ↔ chaud'] = comparaison['Froid ↔ chaud'].astype(int)
display(comparaison)
table(comparaison,'14_test')
rapport = pd.concat({n:pd.DataFrame(mt.classification_report(yt,p,labels=[0,1,2],
    target_names=niveaux,output_dict=True,zero_division=0)).T.loc[niveaux] for n,p in tous.items()},
    names=['Méthode','Classe'])
display(rapport.loc[elu])
table(rapport,'15_test_classes')
detail = pd.DataFrame({'cible':cible[test].repeat(N),'bloc':idt%N,'T_observée':Y[test].ravel(),
                       'vrai':yt,'estimation_cumuls':impute[idt//N],**tous})
detail.to_csv(OUT/'16_predictions_test.csv.gz',index=False,float_format='%.5f',
              compression={'method':'gzip','compresslevel':1})

# %% [markdown]
# **Comment lire les matrices ?** Les lignes sont les classes réelles et les colonnes les prévisions. Chaque ligne totalise 100 % à l’arrondi près. La diagonale donne donc le rappel par classe. Les effectifs bruts sont aussi exportés pour vérifier les calculs.

# %%
fig,axs = plt.subplots(2,3,figsize=(11,6),layout='constrained')
matrices = {}
for (nom,p),ax in zip(pred.items(),axs.flat):
    cm = mt.confusion_matrix(yt,p,labels=[0,1,2])
    matrices[nom] = pd.DataFrame(cm,index=niveaux,columns=niveaux)
    pct = 100*cm/cm.sum(axis=1,keepdims=True)
    ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
    for i,j in np.ndindex(3,3):
        ax.text(j,i,f'{pct[i,j]:.1f} %',ha='center',va='center',color='white' if pct[i,j]>55 else encre)
    ax.set(xticks=range(3),xticklabels=niveaux,yticks=range(3),yticklabels=niveaux)
    ax.set_title(nom+'  ·  F1 '+format(comparaison.loc[nom,'F1 macro'],'.3f'),fontsize=11)
    ax.tick_params(length=0,labelsize=9)
fig.supylabel('Classe observée',fontsize=11)
fig.supxlabel('Classe prévue',fontsize=11)
figure(fig,'07_confusions')
table(pd.concat(matrices,names=['Méthode','Classe réelle']),'17_confusions')

# %% [markdown]
# **Lecture du test.** La forêt reste première parmi les six modèles (88,88 % d’accuracy et 0,8820 de F1 macro). Elle détecte 85,69 % des cas froids. La classe chaude a la meilleure précision (96,39 %). Les erreurs de la forêt concernent exclusivement deux classes voisines. Le vote dur arrive ensuite (0,8712), juste devant le vote souple (0,8704) et AdaBoost (0,8657). Les votes donnent le même poids au SVM, moins performant ici, ce qui peut affaiblir la forêt. Le SVM apprend sur moins de lignes et sa calibration finale repose sur 2023, année à cumuls estimés. On ne peut donc pas attribuer tout l’écart à l’algorithme seul.
#
# **Réponse à la première question.** La forêt dépasse la persistance de 16,64 points d’accuracy mais reste 4,76 points derrière la climatologie locale. Cette dernière connaît la saison habituelle de chaque bloc grâce aux températures passées. Avec ces entrées et cet horizon, les six modèles ne démontrent aucun gain par rapport à cette référence.
#
# **Temps de calcul.** Le réglage sur échantillon reste utile même avec les paramètres fixés. La prédiction des 130 128 observations a pris à elle seule environ 75 s pour le SVM et 27 s pour KNN, contre moins d’une seconde pour la forêt sur cette machine. Les mesures dépendent du matériel. La comparaison avec le F1 de validation rapide mélange deux effets, la taille d’apprentissage et la période évaluée. Elle ne permet pas d’isoler un gain dû à la taille.

# %% [markdown]
# #### 2.3.7 Erreurs par région, mois, distance aux seuils et incertitude
#
# Une moyenne nationale peut masquer un problème local. On examine l’erreur par bande de latitude, selon l’état des cumuls du **mois de départ** et selon la distance de la température réelle au seuil le plus proche. Cette distance n’est connue qu’après observation. Elle sert au diagnostic et n’entre jamais dans le modèle.
#
# Pour juger la variabilité du résultat, on rééchantillonne aussi les mois par blocs mobiles de trois mois, en gardant ensemble tous les sites d’une date. Le calcul porte sur les matrices de confusion mensuelles. Les 24 mois disponibles donnent une indication de variabilité, insuffisante pour une garantie statistique à long terme.

# %%
p_elu = pred[elu]
ok = (p_elu==yt).reshape(-1,N)
ecart_seuil = np.abs(Y[test].ravel()[:,None]-bornes[1:3]).min(axis=1)
groupes_test = {'Zone':zones[idt%N], 'Cumuls':np.where(impute[idt//N],'Estimés','Observés'),
    'Seuil':np.where(ecart_seuil<=1,'À 1 °C ou moins','Au-delà de 1 °C'),
    'Année':cible[test].year.to_numpy().repeat(N)}
diag = []
for axe,labels in groupes_test.items():
    for lab in np.unique(labels):
        f = labels==lab
        diag.append([axe,lab,f.sum(),100*(yt[f]!=p_elu[f]).mean(),
                     100*(yt[f]!=refs['Climatologie locale'][f]).mean()])
diagnostic = pd.DataFrame(diag,columns=['Découpage','Groupe','Effectif','Erreur modèle (%)','Erreur climatologie (%)'])
display(diagnostic.round(2))
table(diagnostic,'18_erreurs',False)
mensuel = pd.DataFrame({n:100*(p==yt).reshape(-1,N).mean(1) for n,p in tous.items()},index=cible[test])
table(mensuel,'19_accuracy_mensuelle')
fig,axs = plt.subplots(1,2,figsize=(12,4),gridspec_kw={'width_ratios':[1.7,1]},layout='constrained')
for n,c in zip([elu,'Climatologie locale','Persistance'],[vert,bleu,orage]):
    axs[0].plot(mensuel.index,mensuel[n],'.-',color=c,label=n,lw=2)
axs[0].legend(fontsize=9,ncol=3,loc='lower center')
axs[0].set(ylim=(0,103),ylabel='Prévisions exactes (%)')
axs[0].set_title('Résultats mois par mois',loc='left')
graduations = mensuel.index[::3].union(mensuel.index[-1:])
axs[0].set_xticks(graduations,graduations.strftime('%m/%Y'),rotation=35,ha='right')
axs[0].set_xlim(mensuel.index[0],mensuel.index[-1])
axs[0].grid(axis='y',alpha=.2)
p = carte(axs[1],100*(1-ok.mean(0)),elu+' · erreurs (%)','magma_r',0,taille=10)
fig.colorbar(p,ax=axs[1],shrink=.75)
figure(fig,'08_erreurs')
print('Mois le plus difficile',mensuel[elu].idxmin().strftime('%m/%Y'),round(mensuel[elu].min(),1),'% exacts')

# %%
def matrices_mois(p):
    return np.stack([mt.confusion_matrix(a,b,labels=[0,1,2])
        for a,b in zip(yt.reshape(-1,N),p.reshape(-1,N))])
def f1_blocs(p,tirages):
    mat = matrices_mois(p)[tirages].sum(axis=1)
    den = mat.sum(1)+mat.sum(2)
    return (2*np.diagonal(mat,axis1=1,axis2=2)/np.maximum(den,1)).mean(axis=1)
g = np.random.default_rng(SEED)
departs = g.integers(0,test.sum()-2,size=(1000,int(np.ceil(test.sum()/3))))
tirages = (departs[:,:,None]+np.arange(3)).reshape(1000,-1)[:,:test.sum()]
boot = f1_blocs(p_elu,tirages)
delta = boot-f1_blocs(refs['Climatologie locale'],tirages)
for label,vec in [('F1 macro du modèle',boot),('Écart à la climatologie',delta)]:
    print(label,'· quantiles 2,5 %, 50 %, 97,5 %',np.quantile(vec,[.025,.5,.975]).round(4))

# %% [markdown]
# En octobre 2024, l’accuracy de la forêt tombe à 63,56 %. Pour les températures à un degré ou moins d’un seuil, le taux d’erreur atteint 39,05 %, contre 6,57 % ailleurs. Sur les trois mois de test alimentés par des cumuls estimés (janvier à mars 2024), il est de 14,69 % contre 10,61 % sur le reste. Cette différence est aussi liée à la saison et ne mesure pas à elle seule l’effet de l’imputation. L’intervalle empirique central de l’écart de F1 à la climatologie reste négatif, de −0,074 à −0,029.

# %% [markdown]
# #### 2.3.8 Importance des variables par permutation
#
# On permute une colonne à la fois, trois fois, dans un sous-ensemble de test identique pour les treize variables. La baisse de F1 macro mesure l’information perdue par la forêt. Une variable redondante peut sembler peu utile si une autre la remplace. Permuter le mois peut aussi créer des combinaisons météorologiques inhabituelles. Ce diagnostic ne sert plus à modifier la sélection.

# %%
ix = g.choice(len(yt),5000,replace=False)
perm = permutation_importance(modeles['Forêt'],Xt[ix],yt[ix],scoring='f1_macro',
                              n_repeats=3,random_state=SEED)
importance = pd.DataFrame({'baisse F1':perm.importances_mean,'écart-type':perm.importances_std},
                         index=features).sort_values('baisse F1')
fig,ax = plt.subplots(figsize=(8,4),layout='constrained')
ax.barh(importance.index,importance['baisse F1'],xerr=importance['écart-type'],color=vert)
ax.set_title('Perte de F1 macro après permutation · forêt',loc='left')
ax.axvline(0,color=encre,lw=.6)
figure(fig,'09_importance')
table(importance,'20_importances')
display(importance.tail(4).iloc[::-1])

# %% [markdown]
# Mélanger les mois coûte environ 0,182 de F1, devant le rayonnement thermique (0,135) et le solaire (0,097). Les faibles baisses, parfois négatives, observées pour l’eau ne suffisent pas à conclure que la pluie est inutile. L’importance est propre à la forêt et au sous-ensemble évalué.

# %% [markdown]
# #### 2.3.9 Étude de cas · prévoir décembre 2025 depuis novembre
#
# On reprend les onze mesures de novembre 2025 et le calendrier, puis on compare la carte prévue à celle des températures observées en décembre. Ce mois est déjà inclus dans le test. Le calcul direct doit reproduire exactement ses 5 422 prédictions. L’exercice est rétrospectif, car les moyennes de réanalyse ne sont pas nécessairement publiées au début du mois à prévoir.

# %%
ids_fin = (len(dates)-2)*N + np.arange(N)
X_fin = entrees(ids_fin)
derniere = predictions({n:m.predict_proba(scalers[n].transform(X_fin)) for n,m in modeles.items()})[elu]
observee = classe(T[-1])
assert np.array_equal(derniere,p_elu[-N:])
sortie = sites[['lat','lon']].assign(source=dates[-2],cible=dates[-1],
        prévue=np.array(niveaux)[derniere],observée=np.array(niveaux)[observee],T_cible=T[-1])
table(sortie,'21_decembre_2025')
fig,axs = plt.subplots(1,3,figsize=(11.8,4.1),layout='constrained')
for ax,v,titre in zip(axs,[derniere,observee],['Prévision · '+elu,'Classe observée']):
    carte(ax,v,titre,ListedColormap(palette),-.5,2.5,11)
carte(axs[2],(observee!=derniere).astype(int),'Erreurs en violet',
      ListedColormap(['#dee9e8','#733c82']),-.5,1.5,11)
fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(palette,niveaux)],
           loc='outside lower center',ncol=3)
figure(fig,'10_decembre_2025')
display(pd.crosstab(sortie.observée,sortie.prévue))
print('Décembre 2025 · accuracy',round((observee==derniere).mean(),4))
del modeles,Xf,Xt,detail,pt,X0,Xv
_ = gc.collect()

# %% [markdown]
# Le même classifieur passe de 97,82 % de prévisions exactes en novembre à **72,93 % en décembre 2025**. Sur les 1 468 erreurs de décembre, 1 463 sont des blocs froids annoncés modérés. La carte situe ces erreurs surtout au centre et au sud du pays. La moyenne sur deux ans cache donc des écarts importants d’un mois à l’autre.

# %% [markdown]
# ## 3. Step 3 — Unsupervised Machine Learning (Clustering)
#
# Chaque année, on regroupe les 5 422 blocs à partir des profils préparés en 1.3.4 et 1.3.5. Le nombre de groupes n’est pas imposé par les trois classes de la partie supervisée. Nous comparons quatre méthodes dans deux représentations des données, puis nous suivons les groupes de la solution retenue sur les onze années.
#
# Le calcul repart des 59 642 profils annuels. L’annexe relit les fichiers pour contrôler les 88 combinaisons et l’accord des groupes suivis avec les partitions sélectionnées.

# %% [markdown]
# ### 3.1 Implémentation des quatre algorithmes

# %% [markdown]
# #### 3.1.1 K-Means
#
# K-Means minimise la somme des distances au carré aux centres. On teste 2 à 6 groupes avec plusieurs initialisations. Les trois classes de température supervisées ne fixent pas ce nombre.

# %%
methodes = ['K-Means','DBSCAN','AGNES','AE + K-Means']
ks = range(2,7)
def kmeans(x,k,seed=SEED):
    return KMeans(n_clusters=k,n_init=12,random_state=seed).fit_predict(x)

# %% [markdown]
# #### 3.1.2 DBSCAN
#
# DBSCAN cherche des zones denses et peut laisser du bruit, étiqueté −1. On teste plusieurs nombres minimums de voisins. Au lieu de fixer une distance absolue inadaptée après ACP, on prend plusieurs quantiles de la distance au voisin de rang *m*, point lui-même inclus. La règle est fixe, le rayon numérique dépend du nuage.

# %%
def distances_voisins(x,m):
    nn = NearestNeighbors(n_neighbors=m,algorithm='ball_tree').fit(x)
    return nn.kneighbors(x)[0][:,-1]

def densite(x,m,q,distances=None):
    if distances is None:
        distances = distances_voisins(x,m)
    eps = float(np.quantile(distances,q))
    labels = DBSCAN(eps=eps,min_samples=m,algorithm='ball_tree').fit_predict(x)
    return labels,eps

# %% [markdown]
# #### 3.1.3 AGNES · classification ascendante hiérarchique
#
# AGNES commence par un groupe par bloc et fusionne les groupes les plus proches. On compare Ward, qui limite l’augmentation d’inertie, et la liaison moyenne, fondée sur les distances entre paires. Une même hiérarchie donne plusieurs coupes.

# %%
def hierarchie(x,lien):
    return linkage(x,method=lien,metric='euclidean')

def agnes(x,k,lien):
    arbre = hierarchie(x,lien)
    return cut_tree(arbre,n_clusters=k).ravel()

# %% [markdown]
# #### 3.1.4 AutoEncoder-KMeans · apprentissage d’une représentation non linéaire
#
# L’association d’un autoencodeur et de K-Means apprend à reconstruire le profil en passant par un petit nombre de neurones. Le réseau est entraîné avec le profil lui-même comme sortie. On récupère les activations au goulot, puis on applique K-Means à ces codes standardisés. Le réseau non linéaire peut représenter des courbures. Une bonne reconstruction ne garantit pas des groupes séparés.
#
# L’autoencodeur utilise trois couches cachées de tailles 16, *d*, 16, l’activation tanh et une sortie linéaire. L’arrêt anticipé surveille 15 % des profils de la même année. On suit la perte de reconstruction et on teste deux dimensions du code.

# %%
def encoder(x,d,seed=SEED):
    assert 0<d<x.shape[1]
    ae = MLPRegressor(hidden_layer_sizes=(16,d,16),activation='tanh',
         solver='adam',batch_size=256,learning_rate_init=.006,max_iter=240,
         early_stopping=True,validation_fraction=.15,n_iter_no_change=10,
         tol=.001,random_state=seed)
    ae.fit(x,x)
    h = x
    for w,b in zip(ae.coefs_[:2],ae.intercepts_[:2]):
        h = np.tanh(h@w+b)
    return StandardScaler().fit_transform(h),ae

def autoencoder_kmeans(x,k,d,seed=SEED):
    codes,_ = encoder(x,d,seed)
    return kmeans(codes,k,seed)

# %% [markdown]
# Pour comparer les méthodes, on utilise une fonction commune. Elle renvoie une étiquette par bloc dans l’ordre initial. Le code −1 est réservé au bruit de DBSCAN.

# %%
def partition(x,nom,p,seed=SEED):
    if nom=='K-Means':
        return kmeans(x,p[0],seed)
    if nom=='DBSCAN':
        return densite(x,*p)[0]
    if nom=='AGNES':
        return agnes(x,*p)
    if nom=='AE + K-Means':
        return autoencoder_kmeans(x,*p,seed=seed)
    raise ValueError(nom)

# %% [markdown]
# ### 3.2 Réglage des paramètres sur deux années pilotes

# %% [markdown]
# #### 3.2.1 Standardisation et représentations avec et sans PCA
#
# On règle les méthodes sur **2015 et 2025**, deux années complètes sans cumul estimé. Elles permettent de tester les deux extrémités de la décennie. Les autres années servent à examiner la robustesse des réglages. Elles ne constituent pas un test indépendant puisque les pentes couvrent toute la période.
#
# Pour éviter qu’un changement de repère efface un décalage général de température, nous ajustons un seul standardiseur sur les deux années de réglage. Une analyse en composantes principales (ACP, ou PCA) commune conserve au moins 95 % de leur variance. Chaque algorithme recevra successivement les 30 colonnes standardisées puis les axes retenus. On réévaluera les étiquettes dans **les mêmes 30 dimensions**. Mesurer chaque silhouette dans un espace différent avantagerait parfois artificiellement une projection.

# %%
reglage = [0,len(annees)-1]
def standardise(a):
    sc = StandardScaler().fit(np.vstack(a[reglage]))
    return np.stack([sc.transform(ligne) for ligne in a])
Z = standardise(profils)
pca = PCA(n_components=.95,svd_solver='full').fit(np.vstack(Z[reglage]))
P = np.stack([pca.transform(z) for z in Z])
espaces = {'Sans':Z,'Avec':P}
print(f'ACP · {P.shape[2]} axes sur 30 · variance conservée {100*pca.explained_variance_ratio_.sum():.2f} %')
charges = pd.DataFrame(pca.components_.T,index=colonnes,columns=[f'PC{i+1}' for i in range(P.shape[2])])
table(charges,'24_axes_acp')
for col in charges.columns[:3]:
    print(col,'· plus forts coefficients absolus',', '.join(charges[col].abs().nlargest(4).index))
fig,axs = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
v = np.cumsum(pca.explained_variance_ratio_)*100
axs[0].plot(range(1,len(v)+1),v,'o-',color=vert)
axs[0].set(xticks=range(1,len(v)+1),xlabel='Axes retenus',ylabel='Variance cumulée (%)',ylim=(0,102))
axs[0].axhline(95,ls='--',c=orage)
axs[0].set_title('Compression des profils',loc='left')
p = axs[1].scatter(P[0,:,0],P[0,:,1],c=ta[0],cmap='YlOrRd',s=4,alpha=.8)
axs[1].set(xlabel='PC1',ylabel='PC2')
axs[1].set_title('Profils de 2015 · température (°C)',loc='left')
fig.colorbar(p,ax=axs[1])
figure(fig,'12_acp')

# %% [markdown]
# Six axes conservent 95,95 % de la variance des années pilotes. Les charges les plus fortes du premier axe concernent surtout la température. Le deuxième combine notamment le rayonnement et l’anomalie thermique. Conserver la variance globale n’assure pas la préservation de petites régions particulières.

# %% [markdown]
# #### 3.2.2 Grilles de recherche et règles de sélection sur 2015 et 2025
#
# Pour chaque représentation et chaque méthode, on cherche **un réglage commun aux deux années**. Le calcul de la silhouette pendant la recherche utilise les mêmes 1 400 blocs tirés sans remise. Toutes les partitions sont entraînées sur la grille entière. Les indices définitifs seront recalculés sur tous les points classés.
#
# Pour DBSCAN, il est facile d’obtenir une belle silhouette en rejetant les profils difficiles. On retranche donc à la silhouette la part de bruit, puis une pénalité de 0,20 si le deuxième groupe représente moins de 3 % des blocs. Un seul groupe ne donne aucune silhouette. Ces pénalités sont un choix de réglage pour une carte nationale, pas un indice universel. On publie les valeurs brutes et le rayon utilisé pour chaque essai.
#
# | Méthode | Valeurs testées pour une année et une représentation | Nombre d’essais |
# |---|---|---|
# | K-Means | 2, 3, 4, 5 ou 6 centres, 12 initialisations chacun | 5 |
# | DBSCAN | 10, 30 ou 60 voisins avec les quantiles 0,50, 0,70, 0,85, 0,925, 0,975 et 0,995 | 18 |
# | AGNES | 2 à 6 groupes avec liaison de Ward ou liaison moyenne | 10 |
# | AutoEncoder-KMeans | 2 à 6 groupes et 2 ou 3 neurones au goulot | 10 |
#
# Au total, 43 essais × 2 années × 2 représentations donnent 172 configurations évaluées. Pour une liaison donnée, on réutilise le même arbre pour toutes les coupes. De même, un réseau entraîné fournit les codes pour les cinq valeurs de *k*.

# %%
sonde = np.random.default_rng(SEED).choice(N,1400,replace=False)
def statut(lab):
    tailles = np.unique(lab[lab>=0],return_counts=True)[1]
    return len(tailles),np.mean(lab>=0),sorted(tailles,reverse=True)

def chercher(i,mode):
    x,z = espaces[mode][i],Z[i]
    dmat = cdist(z[sonde],z[sonde])
    essais_i = []
    def ajouter(nom,p,lab,eps=np.nan,erreur=np.nan):
        k,couv,tailles = statut(lab)
        v = lab[sonde]
        masque = v>=0
        nb = len(np.unique(v[masque]))
        sil = np.nan
        if 1<nb<masque.sum():
            sil = mt.silhouette_score(dmat[np.ix_(masque,masque)],v[masque],metric='precomputed')
        second = tailles[1]/N if k>1 else 0
        wcss = sum(((z[lab==j]-z[lab==j].mean(0))**2).sum() for j in np.unique(lab[lab>=0]))
        essais_i.append({'année':annees[i],'ACP':mode,'méthode':nom,'params':p,
            'k':k,'rayon':eps,'couverture':couv,'2e part':second,'silhouette':sil,'WCSS':wcss,
            'MSE réseau':erreur,'critère':sil-(1-couv)-.20*(second<.03)})
    for k in ks:
        ajouter('K-Means',(k,),kmeans(x,k))
    for lien in ['ward','average']:
        arbre = hierarchie(x,lien)
        coupes = cut_tree(arbre,n_clusters=list(ks))
        for j,k in enumerate(ks):
            ajouter('AGNES',(k,lien),coupes[:,j])
    for m in [10,30,60]:
        dist = distances_voisins(x,m)
        for q in [.50,.70,.85,.925,.975,.995]:
            lab,eps = densite(x,m,q,dist)
            ajouter('DBSCAN',(m,q),lab,eps)
    for d in [2,3]:
        code,ae = encoder(x,d)
        erreur = np.mean((ae.predict(x)-x)**2)
        for k in ks:
            ajouter('AE + K-Means',(k,d),kmeans(code,k),erreur=erreur)
    return essais_i

recherche = pd.DataFrame([r for i in reglage for mode in espaces for r in chercher(i,mode)])
table(recherche,'25_recherche_clustering',False)
print('Nombre total d’essais',len(recherche))

# %% [markdown]
# #### 3.2.3 Paramètres retenus, coude, dendrogramme et reconstruction

# %%
groupes = ['méthode','ACP','params']
resume = recherche.groupby(groupes,sort=False).agg(
    valides=('critère','count'),critère=('critère','mean'),silhouette=('silhouette','mean'),
    couverture=('couverture','mean'),k_min=('k','min'),k_max=('k','max')).reset_index()
# En cas de partition dégénérée, on favorise d’abord le nombre d’années évaluables.
top = (resume.sort_values(['valides','critère'],ascending=False,kind='stable')
       .drop_duplicates(['méthode','ACP']).set_index(['méthode','ACP']).sort_index())
param_cluster = top.params.to_dict()
display(top.round(4))
table(top,'26_parametres_clustering')

# %% [markdown]
# Le coude de l’inertie et la silhouette ne répondent pas à la même question. L’inertie baisse mécaniquement avec le nombre de centres. On cherche le point où un centre supplémentaire réduit beaucoup moins la dispersion. Le dendrogramme montre les dernières fusions de Ward. Les nombres entre parenthèses indiquent des effectifs. La courbe des distances illustre le choix de rayon. Enfin, une baisse de la perte de reconstruction confirme que l’autoencodeur apprend à reproduire ses entrées.

# %%
fig,axs = plt.subplots(2,2,figsize=(11,7),layout='constrained')
for i,c in zip(reglage,[bleu,orage]):
    sub = recherche[(recherche.année==annees[i])&(recherche.ACP=='Sans')&
                    (recherche.méthode=='K-Means')].sort_values('k')
    axs[0,0].plot(sub.k,sub.WCSS/N,'o-',label=str(annees[i]),c=c)
    m,q = param_cluster['DBSCAN','Sans']
    dist = np.sort(distances_voisins(Z[i],m))
    axs[1,0].plot(np.linspace(0,100,N),dist,c=c,label=str(annees[i]))
    _,ae = encoder(Z[i],param_cluster['AE + K-Means','Sans'][1])
    axs[1,1].plot(ae.loss_curve_,c=c,label=str(annees[i]))
axs[0,0].set(title='K-Means · inertie par bloc',xlabel='Nombre de groupes',xticks=list(ks))
dendrogram(hierarchie(Z[0],'ward'),truncate_mode='lastp',p=9,ax=axs[0,1],
           leaf_font_size=8,above_threshold_color=encre)
axs[0,1].set_title('AGNES · dernières fusions en 2015')
axs[1,0].axvline(q*100,ls='--',lw=1,c=encre)
axs[1,0].set(title=f'DBSCAN · distance au voisin de rang {m}',xlabel='Percentile (%)')
axs[1,1].set(title='Autoencodeur · perte de reconstruction',xlabel='Époque',yscale='log')
for ax in [axs[0,0],axs[1,0],axs[1,1]]:
    ax.legend()
figure(fig,'13_reglages')

# %% [markdown]
# Les 172 essais retiennent deux groupes pour K-Means, AGNES et les deux variantes de l’autoencodeur. AGNES préfère la liaison moyenne. DBSCAN utilise 60 voisins et le 85ᵉ percentile, soit des rayons différents avec et sans projection. Ce choix a donné deux groupes sur les années pilotes. Le nombre reste libre pour les autres années.

# %% [markdown]
# ### 3.3 Application des quatre algorithmes à chaque année

# %% [markdown]
# #### 3.3.1 Indicateurs de qualité et limites de chaque métrique
#
# | Indicateur | Sens recherché | Ce qu’il mesure et sa limite |
# |---|---|---|
# | Silhouette | élevé, jusqu’à 1 | Un point est-il plus proche de son groupe que des autres en moyenne ? Les groupes allongés peuvent être pénalisés. |
# | Davies–Bouldin (DB) | faible | Dispersion par rapport aux centres voisins. Les centres représentent mal des formes courbes. |
# | Calinski–Harabasz (CH) | élevé | Rapport entre dispersions inter et intra corrigé des degrés de liberté. Il dépend des effectifs et favorise les groupes compacts. |
# | WCSS | faible à *k* et effectif fixes | Somme des carrés des distances aux centres. Elle baisse avec *k* et aussi lorsqu’on retire du bruit. |
# | Dunn | élevé | Distance minimale entre deux groupes divisée par le plus grand diamètre interne. Un seul point frontalier peut faire chuter l’indice. |
# | Couverture | proche de 100 % | Part des blocs classés. Elle complète les indices calculés hors bruit. |
# | ARI | proche de 1 | Accord de deux partitions corrigé du hasard et indépendant des noms. La stabilité ne prouve pas la justesse physique. |
#
# Les indices internes écartent les points −1 de DBSCAN. Une partition avec moins de deux groupes reçoit des valeurs manquantes. Le nombre de cas évaluables figure dans la synthèse. La silhouette et Dunn sont calculés par tranches pour éviter de stocker toutes les distances. Pour un point *i*, la silhouette vaut *(b − a) / max(a, b)*, où *a* exclut le point lui-même et *b* est la plus petite distance moyenne à un autre groupe. Un singleton reçoit zéro.

# %%
def separation(z,labels):
    ordre = np.argsort(labels)
    x = z[ordre]
    _,l,nb = np.unique(labels[ordre],return_inverse=True,return_counts=True)
    debuts = np.cumsum(np.r_[0,nb[:-1]])
    total,inter,intra = 0.,np.inf,0.
    for j in range(0,len(x),256):
        sl = slice(j,j+256)
        d = cdist(x[sl],x)
        meme = l[sl,None]==l[None,:]
        inter = min(inter,d.min(where=~meme,initial=np.inf))
        intra = max(intra,d.max(where=meme,initial=0))
        sommes = np.add.reduceat(d,debuts,axis=1)
        lignes = np.arange(len(d))
        a = sommes[lignes,l[sl]]/np.maximum(nb[l[sl]]-1,1)
        sommes[lignes,l[sl]] = np.inf
        b = (sommes/nb).min(1)
        total += np.where(nb[l[sl]]>1,(b-a)/np.maximum(np.maximum(a,b),1e-12),0).sum()
    return total/len(x),inter/max(intra,1e-12)

def indices(z,lab):
    k,couv,tailles = statut(lab)
    r = {'k':k,'couverture':couv,'bruit':int((lab<0).sum()),
         'part_max':max(tailles,default=0)/len(lab)}
    x,l = z[lab>=0],lab[lab>=0]
    if 1<k<len(l):
        sil,dunn = separation(x,l)
        w = sum(((x[l==j]-x[l==j].mean(0))**2).sum() for j in np.unique(l))
        r.update({'silhouette':sil,'Dunn':dunn,'DB':mt.davies_bouldin_score(x,l),
             'CH':mt.calinski_harabasz_score(x,l),'WCSS':w,
             'inter (%)':100*(1-w/((x-x.mean(0))**2).sum())})
    return r

# Vérification indépendante sur un petit nuage.
z0 = Z[0,sonde[:350]]
l0 = kmeans(z0,3)
assert np.isclose(separation(z0,l0)[0],mt.silhouette_score(z0,l0))
print('Silhouette vérifiée avec scikit-learn.')

# %% [markdown]
# #### 3.3.2 Calcul des partitions de 2015 à 2025 et mesure de la stabilité
#
# Chaque année, les groupes sont réappris sur tous ses blocs avec le réglage fixé. Les deux années de réglage font aussi l’objet de deux réajustements sur 85 % des blocs. L’ARI compare chaque sous-partition à la partition complète restreinte aux mêmes points. Le bruit y reste une étiquette à part entière. Les sous-échantillons identiques pour toutes les méthodes testent la sensibilité aux points retirés et à la graine, à standardisation et ACP fixes.

# %%
def stabilite(x,nom,p,lab):
    valeurs = []
    for seed in [17,73]:
        ix = np.random.default_rng(seed).choice(len(lab),int(.85*len(lab)),replace=False)
        alt = partition(x[ix],nom,p,seed)
        valeurs.append(mt.adjusted_rand_score(lab[ix],alt))
    return np.mean(valeurs)

def comparer_annee(i):
    lignes,aff = [],{}
    for nom in methodes:
        for mode,source_x in espaces.items():
            x = source_x[i]
            params = param_cluster[nom,mode]
            debut = time.perf_counter()
            lab = partition(x,nom,params)
            sec = time.perf_counter()-debut
            aff[nom,mode] = lab
            r = indices(Z[i],lab)
            r['stabilité'] = stabilite(x,nom,params,lab) if i in reglage else np.nan
            r['secondes'] = sec
            if nom=='DBSCAN':
                r['rayon'] = np.quantile(distances_voisins(x,params[0]),params[1])
            lignes.append({'année':annees[i],'méthode':nom,'ACP':mode,**r})
    return lignes,aff

annuel_scores,affectations = [],{}
for i in reglage+[j for j in range(len(annees)) if j not in reglage]:
    mesures,affectations[i] = comparer_annee(i)
    annuel_scores.extend(mesures)
    table(pd.DataFrame(annuel_scores),'27_indicateurs_annuels',False)

resultats = pd.DataFrame(annuel_scores).sort_values(['année','méthode','ACP'])
assert len(resultats)==len(annees)*8
sorties = pd.DataFrame({f'{n} · {m}':np.concatenate([affectations[i][n,m] for i in range(len(annees))])
                        for n in methodes for m in espaces},index=index_an)
sorties.to_csv(OUT/'28_etiquettes_brutes.csv.gz',compression={'method':'gzip','compresslevel':1})
print(len(resultats),'partitions ·',len(sorties),'profils annuels')
table(resultats,'27_indicateurs_annuels',False)
couverture_calendrier = resultats.groupby(['année','méthode','ACP']).size().unstack(['méthode','ACP'])
assert couverture_calendrier.shape == (len(annees),8)
assert couverture_calendrier.eq(1).all().all()
display(couverture_calendrier)

# %% [markdown]
# Chaque 1 du tableau correspond à une partition calculée pour une année et une variante. Les 88 calculs sont présents. Une partition produite par DBSCAN peut ne contenir qu’un seul groupe hors bruit. Ce cas est comptabilisé, puis exclu du calcul des indices nécessitant plusieurs groupes.

# %% [markdown]
# ### 3.4 Évaluation comparative et choix de l’algorithme

# %% [markdown]
# #### 3.4.1 Comparaison des quatre méthodes sur les années pilotes et sur toute la période

# %%
def synthese(data):
    return data.groupby(['méthode','ACP']).agg(
        années=('année','size'),valides=('silhouette','count'),
        k_min=('k','min'),k_max=('k','max'),couverture=('couverture','mean'),
        silhouette=('silhouette','mean'),DB=('DB','mean'),CH=('CH','mean'),
        Dunn=('Dunn','mean'),WCSS=('WCSS','mean'),stabilité=('stabilité','mean'),
        secondes=('secondes','mean'))

pilote = resultats.année.isin(annees[reglage])
criteres = synthese(resultats[pilote])
globales = synthese(resultats)
display(Markdown('**Deux années de réglage**'))
display(criteres.round(4))
display(Markdown('**Onze années · stabilité mesurée sur les deux années de réglage**'))
display(globales.round(4))
table(criteres,'29_reglage_indices')
table(globales,'30_comparaison_globale')

# %% [markdown]
# #### 3.4.2 Effet de la PCA sur les huit variantes
#
# On compare la silhouette et la couverture moyennes, puis l’accord des affectations avec et sans projection. Un ARI proche de 1 signifie que la partition a peu changé, même si les numéros de groupes ont été permutés. Pour DBSCAN, on distingue aussi les cas où il n’y a qu’un groupe. Une forte concordance entre deux partitions dégénérées serait trompeuse.

# %%
effets = []
for n in methodes:
    for i,a in enumerate(annees):
        brut_i,proj_i = (affectations[i][n,m] for m in espaces)
        if min(statut(brut_i)[0],statut(proj_i)[0])<2:
            accord = np.nan
        else:
            accord = mt.adjusted_rand_score(brut_i,proj_i)
        effets.append([n,a,accord])
accords = pd.DataFrame(effets,columns=['méthode','année','ARI']).set_index(['méthode','année'])
table(accords,'31_accord_avec_sans_acp')
impact = accords.groupby(level=0).agg(['count','mean','min','max'])
display(impact.round(3))

fig,axs = plt.subplots(1,3,figsize=(11.8,3.4),layout='constrained')
for ax,col,nom in zip(axs,['silhouette','couverture','stabilité'],
                      ['Silhouette moyenne','Couverture moyenne','Stabilité sur deux années']):
    for m,d,c in [('Sans',-.18,bleu),('Avec',.18,vert)]:
        v = globales.xs(m,level=1).loc[methodes,col].to_numpy()
        barres = ax.barh(np.arange(4)+d,v,.33,label=m+' ACP',color=c)
        ax.bar_label(barres,fmt='%.3f',fontsize=8,padding=3)
    ax.set_yticks(range(4),methodes if ax==axs[0] else ['']*4)
    ax.invert_yaxis()
    ax.set_title(nom,fontsize=10)
    ax.set_xlim(0,.78 if col=='silhouette' else 1.28)
    ax.tick_params(length=0)
    ax.grid(axis='x',alpha=.12)
axs[0].legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2,fontsize=8)
figure(fig,'14_comparaison_acp')

# %% [markdown]
# Les versions optimisées de l’autoencodeur ont des tailles de code différentes. Pour isoler l’effet de l’ACP, on effectue aussi la comparaison avec deux neurones dans les deux cas sur les deux années de réglage. Les trois autres méthodes ont conservé les mêmes hyperparamètres avec et sans ACP.

# %%
temoin = []
for i in reglage:
    for m in espaces:
        lab = partition(espaces[m][i],'AE + K-Means',(2,2))
        temoin.append([annees[i],m,indices(Z[i],lab)['silhouette']])
controle_ae = pd.DataFrame(temoin,columns=['année','ACP','silhouette']).pivot(
                   index='année',columns='ACP',values='silhouette')
display(controle_ae)
table(controle_ae,'32_autoencodeur_code_fixe')

# %% [markdown]
# L’accord avec et sans ACP est élevé pour K-Means (ARI moyen de 0,967). Pour l’autoencodeur optimisé, il tombe à 0,184. Le contrôle à taille de code identique nuance ce résultat. En 2015, les silhouettes sont proches (0,438 et 0,441), mais en 2025 la version avec ACP passe de 0,291 à 0,445. Une différence entre les variantes optimisées ne peut donc pas être attribuée à la seule projection.

# %% [markdown]
# #### 3.4.3 Choix pour le suivi territorial et justification par les métriques
#
# L’objectif est d’établir une carte où **chaque bloc peut être suivi**. Sur les deux années pilotes, nous demandons une couverture complète et un nombre de groupes constant d’au moins deux. Parmi les configurations qui satisfont ces conditions, nous privilégions l’ARI de stabilité sous rééchantillonnage, puis la silhouette en cas d’égalité. Le CH et les cartes permettent de vérifier qu’une solution stable conserve des contrastes utiles.
#
# La stabilité est mesurée **à l’intérieur d’une année**. Maximiser directement la ressemblance entre 2015 et 2025 risquerait de sélectionner une méthode qui efface les évolutions que l’on cherche à étudier.

# %%
admis = criteres.query('couverture == 1 and valides == 2 and k_min == k_max and k_min >= 2')
methode,mode = admis.sort_values(['stabilité','silhouette'],ascending=False).index[0]
k = int(criteres.loc[(methode,mode),'k_min'])
print('Choix',methode,'·',mode,'ACP ·',k,'groupes')
print('ARI moyen sur les années de réglage',round(criteres.loc[(methode,mode),'stabilité'],4))
display(resultats.query("méthode=='DBSCAN'").pivot(index='année',columns='ACP',
                                       values=['k','bruit','silhouette']).round(3))

# %% [markdown]
# Voici les cartes des quatre méthodes pour la dernière année, avec et sans projection. Les couleurs sont attribuées par température annuelle moyenne croissante au sein de chaque carte. Le gris correspond aux blocs laissés sans groupe par DBSCAN. Une teinte correspond à un rang relatif, distinct des seuils physiques de la classification.

# %%
def ordonner(lab,temp):
    labels = sorted(set(lab)-{-1},key=lambda j:np.average(temp[lab==j],weights=poids[lab==j]))
    rang = np.full(N,-1,dtype=int)
    for j,num in enumerate(labels):
        rang[lab==num] = j
    return rang

fig,axs = plt.subplots(2,4,figsize=(12,6.6),layout='constrained')
for row,m in enumerate(espaces):
    for ax,n in zip(axs[row],methodes):
        labs = ordonner(affectations[len(annees)-1][n,m],ta[-1])
        nc = max(1,labs.max()+1)
        couleurs = [bleu,orage] if nc==2 else plt.cm.coolwarm(np.linspace(.12,.88,nc)).tolist()
        cm = ListedColormap(['#bdc8cd']+couleurs)
        carte(ax,labs,f'{n} · {m.lower()} ACP',cm,-1.5,nc-.5,6)
        ax.set_xticks([])
        ax.set_yticks([])
fig.legend(handles=[Patch(color=c,label=t) for c,t in zip([bleu,orage,'#bdc8cd'],
           ['Plus frais','Plus chaud','Bruit'])],loc='outside lower center',ncol=3)
figure(fig,'15_huit_cartes')

# %% [markdown]
# **Pourquoi K-Means avec ACP ?** Sur les onze années, AGNES avec ACP a une meilleure silhouette moyenne (0,560 contre 0,513). Pourtant, sur les deux années pilotes, sa stabilité n’est que de 0,678 contre 0,992 pour K-Means avec ACP. DBSCAN sans ACP offre un bon Dunn, mais laisse en moyenne 5,28 % des blocs hors groupe et ne sépare qu’un groupe en 2022 et 2024. Avec ACP, seules sept années donnent plusieurs groupes. L’autoencodeur avec ACP obtient une silhouette de 0,570 sur les années pilotes, qui descend à 0,421 sur l’ensemble de la série. Sa stabilité de 0,582 pèse dans la décision.
#
# Les deux versions de K-Means sont proches. L’ACP réduit la dimension de 30 à 6, garde une couverture totale et donne la meilleure stabilité des variantes admissibles. Ce choix privilégie le suivi territorial. Une étude ciblant les profils atypiques pourrait au contraire s’intéresser au bruit de DBSCAN.

# %% [markdown]
# ### 3.5 Analyse de l’évolution des groupes sur la décennie
#
# Pour chaque année, nous reprenons les affectations de la méthode sélectionnée parmi les huit calculées en 3.3. Cela garantit que les cartes et les métriques portent sur les mêmes partitions. On conserve la grille entière et on distingue deux comparaisons, l’une à centres réajustés et l’autre à centres fixes.

# %% [markdown]
# #### 3.5.1 Harmonisation des étiquettes et comparaison à 2015
#
# Les numéros bruts sont arbitraires. On commence en 2015 par nommer les groupes du plus frais au plus chaud. Pour les années suivantes, on apparie leurs centres aux centres de 2015 par l’algorithme hongrois, qui minimise la somme des distances dans les 30 dimensions communes. Un simple échange d’étiquettes ne sera donc pas compté comme un changement.
#
# Deux lectures sont possibles. Le **réajustement annuel** décrit la structure relative de chaque année. Une seconde carte conserve les **centres de 2015** et affecte chaque nouveau profil au plus proche dans l’espace retenu. L’écart entre les deux lectures aide à distinguer mouvement des frontières et évolution des mesures.

# %%
def centres_groupes(x,l):
    return np.vstack([x[l==j].mean(0) for j in range(k)])

def aligner(lab,z,reference):
    cout = cdist(centres_groupes(z,lab),reference)
    lignes,cols = linear_sum_assignment(cout)
    cle = np.empty(k,dtype=int)
    cle[lignes] = cols
    return cle[lab]

labs0 = ordonner(affectations[0][methode,mode],ta[0])
ref30 = centres_groupes(Z[0],labs0)
L = np.stack([aligner(affectations[i][methode,mode],Z[i],ref30) for i in range(len(annees))])
ref_mode = centres_groupes(espaces[mode][0],labs0)
fixes = np.stack([cdist(a,ref_mode).argmin(1) for a in espaces[mode]])
assert np.array_equal(L[0],labs0) and np.all(L>=0)
assert all(mt.adjusted_rand_score(L[i],affectations[i][methode,mode])==1 for i in range(len(annees)))
print('Étiquettes harmonisées ·',L.shape,'· accord initial avec centres fixes',round((L[0]==fixes[0]).mean(),4))
g_noms = ['G1 · plus frais','G2 · plus chaud']
g_couleurs = [bleu,orage]
cmap_g = ListedColormap(g_couleurs)
legende = [Patch(color=c,label=n) for c,n in zip(g_couleurs,g_noms)]
suivi = pd.DataFrame({'groupe':L.ravel()+1,'groupe_fixe':fixes.ravel()+1,'T':ta.ravel(),
         'R':ra.ravel(),'mois_R_estimés':np.repeat(nb_est,N)},index=index_an)
suivi.to_csv(OUT/'33_suivi_blocs.csv.gz',float_format='%.5f',compression={'method':'gzip','compresslevel':1})

# %% [markdown]
# #### 3.5.2 Interprétation des profils thermiques et radiatifs
#
# Nous indiquons l’effectif, la part pondérée du territoire, les moyennes physiques et la latitude moyenne pour chaque groupe. La latitude intervient ici seulement pour décrire la localisation. Les courbes saisonnières permettent de vérifier si les différences persistent en été et en hiver.

# %%
def part(masque):
    return 100*poids[masque].sum()/poids.sum()

description = []
for i,a in enumerate(annees):
    for j in range(k):
        f = L[i]==j
        description.append([a,j+1,f.sum(),part(f),spatial(ta[i],f),spatial(ra[i],f),
                            spatial(sites.lat.to_numpy(),f),np.ptp(spatial(tm[i].T,f))])
groupes_an = pd.DataFrame(description,columns=['année','groupe','blocs','aire (%)','T (°C)','R (W/m²)',
                         'latitude','amplitude T']).set_index(['année','groupe'])
display(groupes_an.loc[[2015,2020,2025]].round(2))
table(groupes_an,'34_profils_groupes')
fig,axs = plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
for ax,v,titre in zip(axs,[tm,rm],['Température (°C)','Rayonnement net (W/m²)']):
    for i,style in zip(reglage,['--','-']):
        for j,c in enumerate(g_couleurs):
            cycle = spatial(v[i].T,L[i]==j)
            ax.plot(range(1,13),cycle,color=c,ls=style,lw=2,label=f'G{j+1} · {annees[i]}')
    ax.set_xticks(range(1,13),mois_fr,rotation=35)
    ax.set_title(titre,loc='left')
    ax.grid(axis='y',alpha=.2)
axs[0].legend(ncol=2,fontsize=8)
figure(fig,'16_profils_groupes')

# %% [markdown]
# En 2015, G1 est surtout septentrional (latitude moyenne 34,5° N) avec 17,41 °C et un bilan thermique net de −92,74 W/m². G2, davantage central et méridional, atteint 24,38 °C et −121,83 W/m². Les deux profils se réchauffent en été. En 2025, ils atteignent respectivement 19,60 et 25,62 °C en moyenne annuelle. Leur composition a changé, il faut donc aussi comparer les lieux un à un.

# %% [markdown]
# #### 3.5.3 Cartes des onze années avec la méthode retenue
#
# Les couleurs et le cadrage sont fixes. Les années marquées d’un astérisque comportent du rayonnement estimé. La petite valeur après l’année indique la part pondérée du groupe le plus chaud. Un déplacement de la frontière peut venir d’un changement de température, du rayonnement ou du réajustement des centres.

# %%
fig,axs = plt.subplots(3,4,figsize=(11.6,8.7),layout='constrained')
for i,(a,ax) in enumerate(zip(annees,axs.flat)):
    marque = ' *' if nb_est[i]>0 else ''
    titre = f'{a}{marque}   ·   {part(L[i]==1):.1f} %'
    carte(ax,L[i],titre,cmap_g,-.5,1.5,5.4)
    ax.set_xticks([])
    ax.set_yticks([])
for ax in axs.flat[len(annees):]:
    ax.axis('off')
axs.flat[-1].legend(handles=legende,loc='center',fontsize=11)
axs.flat[-1].text(.5,.22,'* Rayonnement estimé\nau moins un mois',ha='center',
                   transform=axs.flat[-1].transAxes,fontsize=9)
figure(fig,'17_atlas_annuel')

# %% [markdown]
# #### 3.5.4 Évolution des surfaces, transitions et accord entre années
#
# L’ARI entre deux années consécutives ne dépend pas de l’appariement. La part de surface qui change de groupe en dépend. Observer les deux donne une lecture à la fois statistique et géographique. La matrice de transition compare les **mêmes blocs** aux deux extrémités. Un bloc peut revenir à son groupe de départ après avoir changé plusieurs fois.

# %%
evolution = []
for i,a in enumerate(annees):
    evolution.append([a,part(L[i]==1),part(fixes[i]==1),part(L[i]!=L[0]),
        part(L[i]!=L[i-1]) if i else np.nan,
        mt.adjusted_rand_score(L[i-1],L[i]) if i else np.nan,
        mt.adjusted_rand_score(L[i],fixes[i]),nb_est[i]])
evol = pd.DataFrame(evolution,columns=['année','G2 annuel (%)','G2 fixe (%)','Δ depuis 2015 (%)',
            'Δ annuel (%)','ARI précédent','ARI fixe','mois estimés']).set_index('année')
display(evol.round(3))
table(evol,'35_evolution')
def transitions(a,b,w=None):
    cm = mt.confusion_matrix(a,b,labels=range(k),sample_weight=w)
    return pd.DataFrame(cm,index=['Départ G1','Départ G2'],columns=['Arrivée G1','Arrivée G2'])
flux = transitions(L[0],L[-1])
surfaces = transitions(L[0],L[-1],100*poids/poids.sum())
assert flux.values.sum()==N and np.isclose(surfaces.values.sum(),100)
display(Markdown('**Blocs, puis part du territoire total (%)**'))
display(flux,surfaces.round(2))
table(flux,'36_transitions_blocs')
table(surfaces,'37_transitions_aire')
print('Accord 2015–2025 (ARI)',round(mt.adjusted_rand_score(L[0],L[-1]),4))
changements = (L[1:]!=L[:-1]).sum(0)
print('Part restée dans le même groupe pendant les onze années',round(part(changements==0),2),'%')

# %%
fig,axs = plt.subplots(1,2,figsize=(11,3.7),layout='constrained')
axs[0].plot(annees,evol['G2 annuel (%)'],'o-',c=orage,label='Centres réajustés')
axs[0].plot(annees,evol['G2 fixe (%)'],'s--',c=bleu,label='Centres de 2015')
axs[0].set_title('Part du groupe le plus chaud (%)',loc='left')
axs[0].legend(fontsize=9)
axs[1].bar(annees[1:],evol['Δ annuel (%)'].iloc[1:],color=vert,width=.66)
axs[1].set_title('Surface ayant changé depuis un an (%)',loc='left')
for ax in axs:
    ax.set_xticks(annees[::2])
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
figure(fig,'18_surfaces')
fig,axs = plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
sens = L[-1]-L[0]
carte(axs[0],sens,'Transitions de 2015 à 2025',ListedColormap([bleu,'#dce4e6',orage]),-1.5,1.5,10)
axs[0].legend(handles=[Patch(color=c,label=t) for c,t in zip([bleu,'#dce4e6',orage],
             ['Vers G1','Identique','Vers G2'])],loc='upper center',bbox_to_anchor=(.5,-.07),ncol=3,fontsize=8)
p = carte(axs[1],changements,'Nombre de changements','viridis',0,10,10)
fig.colorbar(p,ax=axs[1],location='bottom',shrink=.8,pad=.06)
lim = np.ceil(np.abs(pente(ta)).max()*10)/10
p = carte(axs[2],pente(ta),'Pente de T · °C par décennie','RdBu_r',-lim,lim,10)
fig.colorbar(p,ax=axs[2],location='bottom',shrink=.8,pad=.06)
figure(fig,'19_transitions')

# %% [markdown]
# La frontière varie surtout dans une bande d’environ 30 à 35° N. Le plus grand changement d’une année à l’autre intervient entre 2024 et 2025 (8,70 % de la surface). Environ **89,16 %** de l’aire conserve toujours le même groupe. L’ARI entre les extrémités atteint 0,676.
#
# Un résultat attire l’attention. Avec les centres réajustés, G2 passe de 83,37 % à 75,58 % de l’aire. Avec les centres de 2015 maintenus fixes, G2 atteint au contraire 85,83 % en 2025. La direction de l’évolution dépend donc du repère choisi.

# %% [markdown]
# #### 3.5.5 Sensibilité aux variables dérivées et au rayonnement estimé
#
# Deux contrôles reprennent le même principe de standardisation et d’ACP à 95 %, avec deux centres par année. Le premier ne conserve que les 24 colonnes mensuelles. Le second ne conserve que les douze températures et élimine ainsi toute influence des rayonnements estimés. On compare les partitions à l’aide de l’ARI. Un faible accord peut venir de la perte d’information physique aussi bien que de l’imputation.
#
# Enfin, pour les lieux ayant changé de groupe entre 2015 et 2025, on mesure directement la différence de température au même endroit. C’est une vérification essentielle avant de parler de réchauffement ou de refroidissement.

# %%
def sensibilite(a):
    z = standardise(a)
    acp = PCA(n_components=.95,svd_solver='full').fit(np.vstack(z[reglage]))
    alternatif = np.stack([kmeans(acp.transform(x),k) for x in z])
    return [mt.adjusted_rand_score(u,v) for u,v in zip(L,alternatif)]
sensibilites = pd.DataFrame({'24 variables T et R':sensibilite(profils[:,:,:24]),
                 '12 températures':sensibilite(tm),'mois estimés':nb_est},index=annees)
table(sensibilites,'38_sensibilite')
display(sensibilites.round(3))
print('Accords moyens selon la présence de cumuls estimés')
display(sensibilites.iloc[:,:2].groupby(nb_est>0).mean().rename(index={True:'Avec',False:'Sans'}))

def changements_physiques():
    rows = []
    for a in range(k):
        for b in range(k):
            masque = (L[0]==a)&(L[-1]==b)
            if not masque.any():
                continue
            dt = ta[-1]-ta[0]
            rows.append([f'G{a+1} → G{b+1}',masque.sum(),part(masque),spatial(dt,masque),
                     100*part(masque&(dt>0))/part(masque),spatial(pente(ta),masque)])
    return pd.DataFrame(rows,columns=['Transition','Blocs','Aire (%)','Δ T (°C)',
                                     'Aire plus chaude (%)','Pente T (°C/décennie)'])
controle = changements_physiques()
display(controle.round(3))
table(controle,'39_transitions_temperature',False)

# %% [markdown]
# **Les 432 blocs qui passent de G2 à G1 se sont-ils refroidis ?** Aucun n’a une moyenne annuelle plus basse en 2025 qu’en 2015. Dans cette bande, le gain moyen pondéré est de **0,73 °C**. Un lieu peut donc se retrouver du côté relativement frais de la nouvelle frontière tout en étant plus chaud qu’au départ. L’ARI moyen avec la variante température seule descend de 0,697 sur les années intactes à 0,619 sur les années touchées. On reste prudent sur le détail des frontières de 2022 à 2024.

# %% [markdown]
# #### 3.5.6 Contrôle du nombre de groupes · deux ou trois régions ?
#
# Les classes supervisées décrivent un mois individuel. Les groupes annuels décrivent un cycle complet. Pour visualiser ce qu’apporte une découpe plus fine, on force exceptionnellement trois centres sur les années pilotes. On compare la silhouette à celle de la partition choisie dans les 30 dimensions standardisées.

# %%
fig,axs = plt.subplots(1,2,figsize=(8.5,4.3),layout='constrained')
for ax,i in zip(axs,reglage):
    trois = ordonner(kmeans(P[i],3),ta[i])
    s3 = separation(Z[i],trois)[0]
    s2 = resultats[(resultats.année==annees[i])&(resultats.méthode==methode)&
                   (resultats.ACP==mode)].silhouette.iloc[0]
    print(annees[i],'· silhouettes à 2 et 3 centres',np.round([s2,s3],3))
    carte(ax,trois,f'{annees[i]} · trois centres',ListedColormap(palette),-.5,2.5,12)
fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(palette,['Frais','Intermédiaire','Chaud'])],
           loc='outside lower center',ncol=3)
figure(fig,'20_trois_centres')

# %% [markdown]
# Le troisième centre fait apparaître une zone intermédiaire. La silhouette descend toutefois de 0,531 à 0,358 en 2015 et de 0,473 à 0,372 en 2025. Deux groupes décrivent mieux la séparation principale selon cet indice. Une carte à trois groupes reste utile pour visualiser les nuances du gradient nord–sud.

# %% [markdown]
# ## Conclusion générale
#
# **Pour prévoir**, la forêt est le meilleur des six classifieurs imposés. Une moyenne historique locale reste plus performante sur les deux années de test. La prochaine expérience serait d’apprendre l’écart à cette moyenne avec des historiques strictement antérieurs et de tester sur plusieurs fenêtres temporelles. Le protocole actuel mesure la prévision à des lieux déjà connus, sans vérifier la généralisation à des sites nouveaux.
#
# **Pour cartographier**, K-Means avec ACP offre deux profils stables et une couverture complète. Le mouvement de leur frontière ne mesure pas directement le réchauffement. La comparaison bloc par bloc et le contrôle à centres fixes évitent cette confusion.
#
# **Limites.** Les moyennes mensuelles masquent les extrêmes quotidiens. L’agrégation atténue les reliefs locaux et le calcul d’aire reste approximatif près du littoral. Les cumuls remplacés par les médianes réduisent la variabilité, surtout en 2023. Avant d’utiliser ces résultats pour une décision climatique, il faudrait récupérer les valeurs de remplacement officielles et prolonger l’étude sur une période beaucoup plus longue.

# %% [markdown]
# ## Annexe A · Vérification de l’énoncé
#
# Les tests suivants reprennent les résultats calculés dans ce carnet. Ils vérifient les dates et les colonnes réellement utilisées, recalculent les scores depuis les prévisions et contrôlent qu’aucune combinaison année, algorithme et représentation ne manque. Le dernier tableau sert aussi d’index pour retrouver chaque réponse.
#
# Les contrôles numériques ne dispensent pas d’interpréter les cartes et les métriques. Les justifications du choix de la méthode et de l’évolution des groupes se trouvent respectivement en 3.4.3 et 3.5.4–3.5.6.

# %%
controles = []

def verifier(section,consigne,condition,preuve):
    if not bool(condition):
        raise AssertionError(f'À revoir en {section} · {consigne}')
    controles.append([section,consigne,'Vérifié',preuve])

attendus = ['d2m','slhf','ssr','str','sshf','ro','e','u10','v10','sp','tp','mois','année']
verifier('1.1','Algérie et période mensuelle',
         geom['type']=='Polygon' and geo['features'][0]['properties']['id']=='DZ'
         and dates.equals(pd.date_range('2015-01-01','2025-12-01',freq='MS')),
         f'{len(dates)} mois consécutifs')
verifier('1.1–1.2','Exploration des douze mesures et des trois régions',
         set(audit_brut.index)==set(champs) and len(champs)==12 and
         len(regions_brutes)==len(regional)==3 and corr.shape==(12,12),
         'Grille native, statistiques et corrélations')
verifier('1.2.1','Réduction spatiale par quatre',
         nb_pts.max()==4 and nb_pts.sum()==terre.sum() and
         N==np.count_nonzero(garde) and sites.index.is_unique,
         f'{N} blocs de 1 à 4 points')
verifier('1.2.2–1.2.4','Contrôle des valeurs et de la cible',
         all(np.isfinite(a).all() for a in brut.values()) and np.array_equal(T,temperature_observee),
         f'{impute.sum()} mois de cumuls estimés, T intacte')
verifier('1.3.1–1.3.3','Onze variables, mois et année au temps t',
         features==attendus and len(features)==13 and 't2m' not in features
         and np.array_equal(entrees(exemple_ids)[:,-2:],np.tile([12,2020],(3,1))),
         '13 entrées, exemple de décembre 2020')
verifier('1.3.1','Température du même bloc à t + 1',
         (source+pd.offsets.MonthBegin()==cible).all()
         and np.array_equal(Y,temperature_observee[1:]) and Y.size==(len(dates)-1)*N,
         f'{Y.size:,} couples consécutifs')
verifier('1.3.2','Trois intervalles de même largeur',
         np.allclose(bornes,np.linspace(Y[appr].min(),Y[appr].max(),4))
         and np.array_equal(np.unique(y),[0,1,2]) and np.array_equal(classe(Y),y),
         f'Largeur de {np.diff(bornes)[0]:.3f} °C')
verifier('1.3.2','Ordre chronologique',
         cible[appr].max()<cible[val].min() and cible[val].max()<cible[test].min()
         and cible[avant_test].max()<cible[test].min() and test.sum()==24,
         'Test intégral de 2024 à 2025')
verifier('1.3.4–1.3.5','Douze T, douze R et six indicateurs dérivés',
         profils.shape==(len(annees),N,30) and np.array_equal(profils[:,:,:12],tm)
         and np.array_equal(profils[:,:,12:24],rm) and np.isfinite(profils).all()
         and np.allclose(profils[:,:,26],pente(ta)) and np.allclose(profils[:,:,29],pente(ra)),
         f'{len(index_an):,} profils de 30 variables')

# %%
verifier('1.1–1.2','Localisation, séries et dispersion',
    vides.sum()==audit_brut.loc['t2m','Points toujours vides'] and len(variabilite)==12
    and all((FIG/f).exists() for f in ['01d_littoral.png','22_moyennes_mensuelles.png','23_boites.png']),
    f'{vides.sum()} centres vides, 12 boîtes')
v=volumes
r0=v['ajoutés']/(v['Froide']-v['ajoutés'])
r1=v['retirés']/(v['Modérée']+v['retirés'])
verifier('2.3.1','Témoin et trois rééquilibrages',
    len(reeq)==120 and reeq.groupby(['modèle','politique']).graine.nunique().eq(5).all()
    and np.allclose(r0,.2*v.politique.isin(['Sur','Mixte']),atol=.001)
    and np.allclose(r1,.2*v.politique.isin(['Sous','Mixte']),atol=.001)
    and politique==ordre.drop('Témoin').idxmax(), '6 modèles × 4 options × 5 tirages')
verifier('2.3.2','Optimisation bayésienne',
    len(recherches)==80 and recherches.groupby(['modèle','graine']).paramètres.nunique().eq(8).all()
    and recherches.query('tour>3').EI.notna().all()
    and final_bo.groupby(['modèle','paramètres']).graine.nunique().eq(5).all()
    and not resume_bo.isna().any().any(),'2 modèles × 5 tirages × 8 essais')
verifier('2.3.3–2.3.5','Séparation des échantillons',
    all(np.all(appr[ids//N]) for ids in sous_jeux.values())
    and val[iv//N].all() and val[idv//N].all() and avant_test[idf//N].all()
    and test[idt//N].all() and len(np.unique(idt))==N*test.sum(),
    'Calibration avant validation ou test')

# %%
classifieurs = {'KNN','SVM','Forêt','Vote dur','Vote souple','AdaBoost'}
verifier('2.1–2.2','Trois classifieurs de base et trois ensembles',
         set(pred)==set(predv)==classifieurs and set(choix)==set(grille),
         'KNN, SVM, forêt, deux votes et AdaBoost')
scores_ok = all(len(p)==N*test.sum() and
    np.isclose(mt.accuracy_score(yt,p),comparaison.loc[n,'Accuracy']) and
    np.isclose(mt.f1_score(yt,p,average='macro'),comparaison.loc[n,'F1 macro']) and
    np.array_equal(mt.confusion_matrix(yt,p),matrices[n].to_numpy()) for n,p in pred.items())
verifier('2.3','Scores et matrices des six modèles',
         scores_ok and elu==bilan_v.loc[list(predv),'F1 macro'].idxmax(),
         f'{len(yt):,} prévisions par modèle')
# Relecture des sorties pour contrôler également les fichiers livrés.
def controle_annuel():
    def lire(n):
        return pd.read_csv(next(OUT.glob(n+'_*')))
    recherche,resultats=lire('25'),lire('27')
    sorties=lire('28').set_index(['année','bloc'])
    index_an=pd.MultiIndex.from_product([annees,range(N)],names=['année','bloc'])
    assert sorties.index.equals(index_an)
    criteres=lire('29').set_index(['méthode','ACP'])
    admis=criteres.query('couverture == 1 and valides == 2 and k_min == k_max and k_min >= 2')
    suivi=lire('33')
    L=suivi.pivot(index='année',columns='bloc',values='groupe').to_numpy()
    methode,mode=admis.sort_values(['stabilité','silhouette'],ascending=False).index[0]
    k=int(criteres.loc[(methode,mode),'k_min'])
    for i,an in enumerate(annees):
        assert mt.adjusted_rand_score(sorties.loc[an,methode+' · '+mode],L[i])==1
    evol=lire('35')
    flux,surfaces=[lire(j).iloc[:,1:] for j in ['36','37']]
    algos = {'K-Means','DBSCAN','AGNES','AE + K-Means'}
    essais_par_methode = recherche.groupby(['année','méthode','ACP']).size()
    verifier('3.1–3.2','Réglage des quatre méthodes sur deux années',
             set(recherche.année)=={2015,2025} and set(recherche.méthode)==algos
             and len(essais_par_methode)==16 and essais_par_methode.min()>1,
             f'{len(recherche)} essais de réglage')
    attendu = pd.MultiIndex.from_product([annees,sorted(algos),['Sans','Avec']])
    obtenu = pd.MultiIndex.from_frame(resultats[['année','méthode','ACP']])
    verifier('3.3','Chaque année avec et sans PCA',
             obtenu.is_unique and obtenu.symmetric_difference(attendu).empty
             and sorties.shape==(len(index_an),8) and sorties.notna().all().all(),
             f'{len(annees)} années × 4 méthodes × 2 variantes')
    verifier('3.4','Indices, bruit, stabilité et sélection',
             {'DB','CH','Dunn','WCSS','silhouette','couverture','stabilité'}.issubset(resultats)
             and resultats.loc[resultats.k>1,'silhouette'].notna().all()
             and resultats.loc[resultats.k<=1,'silhouette'].isna().all()
             and (methode,mode)==admis.sort_values(['stabilité','silhouette'],ascending=False).index[0],
             f'{methode} · {mode.lower()} ACP · {k} groupes')
    verifier('3.5','Cartes et transitions de la méthode retenue',
             L.shape==(len(annees),N) and flux.values.sum()==N and np.isclose(surfaces.values.sum(),100)
             and len(evol)==len(annees) and (FIG/'17_atlas_annuel.png').is_file()
             and (FIG/'19_transitions.png').is_file(),
             f'{len(annees)} cartes, {int((L[0]!=L[-1]).sum())} blocs réaffectés')
controle_annuel()
conformite = pd.DataFrame(controles,columns=['Section','Exigence','État','Résultat'])
display(conformite.set_index('Section'))
table(conformite,'40_verification_enonce',False)
print(len(conformite),'contrôles réussis.')

# %% [markdown]
# ## Annexe B · Données et références
#
# - Muñoz Sabater, J. (2019). [ERA5-Land monthly averaged data from 1950 to present](https://doi.org/10.24381/cds.68d2bb30), Copernicus Climate Change Service, Climate Data Store. Données Copernicus modifiées, 2015–2025. Les calculs et interprétations relèvent de cette étude.
# - ECMWF. [ERA5-Land, documentation des données](https://confluence.ecmwf.int/pages/viewpage.action?pageId=462911184), sections sur les cumuls, les moyennes mensuelles et les erreurs connues.
# - [Simplemaps, contour de l’Algérie](https://simplemaps.com/gis/country/dz), fichier GeoJSON fourni.
# - [Scikit-learn, évaluation du clustering](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation) et [évaluation des classifieurs](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).
#
# Les sorties de l’étape 1 portent les numéros 01 à 09, 22 et 23. Les résultats de l’étape 2 vont de 10 à 21 et ceux du clustering de 24 à 39. La table 40 reprend les contrôles ci-dessus. Les identifiants de bloc renvoient à la grille du fichier 02.
