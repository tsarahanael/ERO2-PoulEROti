```python
MU_EXEC, MU_DISPATCH, DURATION = 2.0, 3.0, 20_000
LAMBDA_HIGH, K_SIM = 2.5, 2
KS, KF = 10, 3

```


```python
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats as sp_stats

from ero2.simulator import MMKSimulator
from ero2.waterfall import WaterfallSimulator
from ero2.channels_dams import ChannelsDamsSimulator
from ero2.montecarlo import run_monte_carlo, run_crn
from ero2.stats import confidence_interval, cohen_d, gini, jain, check_littles_law

plt.rcParams.update({'figure.dpi': 110, 'font.size': 11})
SEED = 42
B    = 50   # Monte Carlo replications
print(f'Python {sys.version}')
print('Modules chargés avec succès.')
```

    Python 3.13.3 (tags/v3.13.3:6280bb5, Apr  8 2025, 14:47:33) [MSC v.1943 64 bit (AMD64)]
    Modules chargés avec succès.
    

---
## La moulinette en chiffres

Statistiques réelles du système de correction automatique d'EPITA (MaaS), extraites le 4 décembre 2026 et rangées dans `forge_data/`. Période de référence : la piscine C/UNIX, du 24 août au 28 septembre 2026, qui est la période la plus chargée de l'année.

**Comment la moulinette fonctionne** : un tag poussé est contrôlé (quota, soumissions en cours), cloné et empaqueté, puis placé dans **une file globale sans limite, servie en FIFO**. Les workers viennent chercher les jobs (modèle pull). Un worker est une VM de 8 vCPU et 8 Go ; il exécute plusieurs jobs en parallèle (3 pour un job de 2 CPU et 2048 Mo, ce qui représente 75 % des jobs). Le résultat repart par une chaîne asynchrone (Kafka) dont la durée n'est pas conservée dans les données.


```python
from ero2.forge import (estimate_params, hourly_arrival_rate_per_s, load_arrivals,
                        load_summary, peak_rate_per_minute)
from ero2.theory import (erlang_c, mm1_sojourn, mmc_mean_queue_length,
                         mmc_mean_sojourn, mmc_mean_wait, mmck_blocking,
                         tandem_mean_sojourn)

PERIODE = 'piscine-2026'
resume  = load_summary(PERIODE)
forge   = estimate_params(PERIODE)
o       = resume['outcomes']
fmt     = lambda n: f'{n:,.0f}'.replace(',', ' ')

print('=== La moulinette en chiffres (piscine C/UNIX 2026) ===')
print(f"Tags poussés            : {fmt(o['pushes'])}")
print(f"Jobs exécutés           : {fmt(o['pipelines'])} (dont {fmt(o['pipelines_rerun'])} relances, "
      f"{o['pipelines_rerun'] / o['pipelines']:.0%})")
print(f"Tags refusés avant test : {fmt(o['submission_status']['ERROR'])} "
      f"({o['submission_status']['ERROR'] / o['pushes']:.1%}) : quota {fmt(o['submission_errors']['QUOTA_EXCEEDED'])}, "
      f"trop en cours {fmt(o['submission_errors']['MAX_IN_FLIGHT_EXCEEDED'])}")
print(f"Pic d'arrivées          : {peak_rate_per_minute(PERIODE):.0f} jobs par minute")
print(f"Pic de jobs en attente  : {fmt(resume['peaks']['queue']['value'])}")
print(f"Attente moyenne (Little): {forge.mean_wait_s:.0f} s")
print(f"Exécution moyenne       : {forge.mean_exec_s:.0f} s (conteneur compris)")
print(f"Taux moyen d'arrivée    : {forge.mean_arrival_rate_per_s * 60:.1f} jobs par minute sur 35 jours")
print(f"Jobs par worker         : {forge.slots_per_worker} (taille de job la plus fréquente)")
```

    === La moulinette en chiffres (piscine C/UNIX 2026) ===
    Tags poussés            : 178 229
    Jobs exécutés           : 191 640 (dont 15 254 relances, 8%)
    Tags refusés avant test : 1 743 (1.0%) : quota 1 103, trop en cours 568
    Pic d'arrivées          : 238 jobs par minute
    Pic de jobs en attente  : 1 775
    Attente moyenne (Little): 59 s
    Exécution moyenne       : 17 s (conteneur compris)
    Taux moyen d'arrivée    : 3.8 jobs par minute sur 35 jours
    Jobs par worker         : 3 (taille de job la plus fréquente)
    


```python
def jours_depuis_le_debut(periode, seuil=1000):
    """Totaux journaliers à partir du premier jour dépassant `seuil` jobs."""
    arr = load_arrivals(periode)
    q = np.nan_to_num(arr.queued)
    jours = arr.bucket.astype('datetime64[D]')
    uniques = np.unique(jours)
    totaux = np.array([q[jours == d].sum() for d in uniques])
    debut = int(np.argmax(totaux >= seuil))
    return np.arange(len(uniques) - debut), totaux[debut:]

def pire_fenetre(serie, largeur=10):
    """Indice de début et taux moyen (par minute) de la fenêtre la plus chargée."""
    moy = np.convolve(serie, np.ones(largeur) / largeur, mode='valid')
    i = int(moy.argmax())
    return i, float(moy[i])

arr = load_arrivals('piscine-2026')
pushes = np.nan_to_num(arr.pushes)
jobs   = np.nan_to_num(arr.queued)
MU_W   = forge.mu_exec_per_worker
cap10, cap13 = 10 * MU_W * 60, 13 * MU_W * 60

i_etu, taux_etu_min = pire_fenetre(pushes)   # pic de pushes d'étudiants
i_rel, taux_rel_min = pire_fenetre(jobs)     # pic de jobs mis en file (toutes origines)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# Figure 1 : même périmètre (activités de la piscine), deux années différentes
for periode, label, couleur in [('piscine-2028', 'Piscine 2025', 'grey'),
                                ('piscine-2029', 'Piscine 2026', 'firebrick')]:
    j, t = jours_depuis_le_debut(periode)
    axes[0].plot(j[:35], t[:35], 'o-', ms=3, label=label, color=couleur)
axes[0].set_xlabel('Jour depuis le début de la piscine')
axes[0].set_ylabel('Jobs mis en file par jour')
axes[0].set_title('Deux piscines, même profil')
axes[0].legend()

# Figures 2 et 3 : les deux types de rafale
for ax, i0, serie, titre in [
    (axes[1], i_etu, pushes, 'Pic des étudiants (pushes)'),
    (axes[2], i_rel, jobs,   'Relance massive (0 push)'),
]:
    fen = slice(i0 - 20, i0 + 40)
    ax.bar(np.arange(60) - 20, serie[fen], color='steelblue', width=0.9)
    ax.axhline(cap10, color='black', ls='--', label='capacité de 10 workers')
    ax.axhline(cap13, color='green', ls=':', label='capacité de 13 workers')
    heure_paris = arr.bucket[i0] + np.timedelta64(2, 'h')
    ax.set_xlabel(f'Minutes depuis le {str(heure_paris)[:16].replace("T", " ")} (Paris)')
    ax.set_ylabel('Arrivées par minute')
    ax.set_title(titre)
axes[1].legend(loc='upper left', fontsize=9)
axes[1].set_ylim(axes[2].get_ylim())
plt.tight_layout()
plt.show()

print(f"Capacité d'un worker vu comme un serveur : µ = {MU_W:.3f} job/s ({MU_W * 60:.1f} par minute)")
print(f'Pic étudiants   : {taux_etu_min:.0f} pushes/min sur 10 min, '
      f'soit ρ = {taux_etu_min / cap10:.2f} avec 10 workers et {taux_etu_min / cap13:.2f} avec 13')
print(f'Relance massive : {taux_rel_min:.0f} jobs/min sur 10 min, '
      f'{pushes[i_rel:i_rel + 13].sum():.0f} push et {jobs[i_rel:i_rel + 13].sum():.0f} jobs sur la rafale')
```


    
![png](output_4_0.png)
    


    Capacité d'un worker vu comme un serveur : µ = 0.176 job/s (10.5 par minute)
    Pic étudiants   : 133 pushes/min sur 10 min, soit ρ = 1.26 avec 10 workers et 0.97 avec 13
    Relance massive : 203 jobs/min sur 10 min, 0 push et 2464 jobs sur la rafale
    

### Lecture des données

- Les dossiers `piscine-2026`, `annee-2025-2026` et `piscine-2029` couvrent **la même période** : ils sont emboîtés (même fenêtre, pas de temps ou périmètre différents) et ne forment pas trois échantillons indépendants. Seule `piscine-2028`, la piscine de 2025, apporte une autre année. La figure de gauche compare donc ces deux piscines, avec le même périmètre (activités de la piscine).
- **La charge moyenne est faible, les rafales sont brèves et intenses** : les workers sont utilisés à environ 34 % de leur CPU en moyenne, mais quelques minutes dépassent largement la capacité (figure de droite). L'attente vécue par les étudiants vient surtout de ces rafales, pas du régime moyen.
- Hypothèse de modélisation : un worker est un serveur du modèle, de débit `slots / temps moyen d'exécution` (3 jobs en parallèle, 17 s). La capacité totale est conservée. Le temps de renvoi n'étant pas mesuré, on le traite comme un paramètre rapide.

---
## Validation préliminaire - Loi de Little et M/M/1 théorique

Avant d'analyser les cas complexes, on valide le simulateur de base contre les formules analytiques connues pour M/M/1.

**Paramètres** : λ = 0.5, µ = 1.0, K = 1 → ρ = 0.5  
**Valeurs théoriques** : E[T] = 1/(µ−λ) = 2.0 s, E[N] = ρ/(1−ρ) = 1.0, utilisation = ρ = 0.5


```python
sim_mm1 = MMKSimulator(lambda_=0.5, mu=1.0)
r_mm1   = sim_mm1.run(duration=100_000, seed=SEED)

E_T_obs  = np.mean(r_mm1.sojourn_times)
E_T_theo = 1.0 / (1.0 - 0.5)          # = 2.0
E_N_obs  = r_mm1.mean_n
rho      = 0.5

print(f'E[T] observé  : {E_T_obs:.4f}  (théorique : {E_T_theo:.4f})')
print(f'E[N] observé  : {E_N_obs:.4f}  (théorique : {rho/(1-rho):.4f})')
print(f'Utilisation   : {r_mm1.server_utilization:.4f}  (théorique : {rho:.4f})')
ok = check_littles_law(E_N_obs, lambda_eff=0.5, mean_t=E_T_obs, tol=0.03)
print(f'Loi de Little (tol 3%) : {"✓ validée" if ok else "✗ violée"}')
```

    E[T] observé  : 2.0199  (théorique : 2.0000)
    E[N] observé  : 1.0121  (théorique : 1.0000)
    Utilisation   : 0.5056  (théorique : 0.5000)
    Loi de Little (tol 3%) : ✓ validée
    

## Validation préliminaire (suite) - Waterfall contre la théorie

Un simulateur n'est utile que s'il retrouve les résultats connus. On compare donc la simulation à la théorie là où elle existe :

| Quantité | Formule | Statut |
|---|---|---|
| E[T], files infinies | M/M/c puis M/M/1 en série (théorème de Burke : la sortie de M/M/c est de Poisson) | exacte |
| Nombre moyen en attente | L<sub>q</sub> = λ·W<sub>q</sub> à chaque étape (formule d'Erlang C) | exacte |
| Taux de refus, étape 1 finie | probabilité de blocage M/M/c/K | exacte |
| Taux de pages blanches | M/M/1/kf alimentée par la sortie de M/M/c/K | approchée (sortie non poissonnienne) |
| Effet du back-up | pas de formule fermée | simulation seule |


```python
DUREE_VALID = 20_000

def contient(ic, valeur):
    return 'oui' if ic[0] <= valeur <= ic[1] else 'non'

# 1) Files infinies : E[T] et nombre moyen de tags en attente
LAM, MU_E, C, MU_D = 1.5, 2.0, 3, 3.0
mc = run_monte_carlo(WaterfallSimulator(lambda_=LAM, mu_exec=MU_E, num_servers=C, mu_dispatch=MU_D),
                     DUREE_VALID, B=B, base_seed=0)
th_T  = tandem_mean_sojourn(LAM, MU_E, C, MU_D)
rho2  = LAM / MU_D
th_Lq = mmc_mean_queue_length(C, LAM, MU_E) + rho2 ** 2 / (1 - rho2)
ic_Lq = confidence_interval([s.mean_queue_length for s in mc.replications])

print('--- Files infinies (λ=1.5, µ=2, K=3, µ_dispatch=3) ---')
print(f'E[T]  simulé {mc.mean_sojourn:.4f}  IC95 [{mc.ci_low:.4f}, {mc.ci_high:.4f}]  théorie {th_T:.4f}  '
      f'théorie dans l\'IC : {contient((mc.ci_low, mc.ci_high), th_T)}')
print(f'Lq    simulé {mc.mean_queue_length:.4f}  IC95 [{ic_Lq[0]:.4f}, {ic_Lq[1]:.4f}]  théorie {th_Lq:.4f}  '
      f'théorie dans l\'IC : {contient(ic_Lq, th_Lq)}')

# 2) Étape 1 finie : taux de refus
mc_r = run_monte_carlo(WaterfallSimulator(lambda_=2.5, mu_exec=2.0, num_servers=2, mu_dispatch=50.0, ks=5),
                       DUREE_VALID, B=B, base_seed=0)
th_rej = mmck_blocking(c=2, K=5, a=2.5 / 2.0)
ic_rej = confidence_interval([s.rejection_rate for s in mc_r.replications])
print('\n--- Étape 1 finie (λ=2.5, µ=2, K=2, ks=5) ---')
print(f'Refus simulé {mc_r.mean_rejection_rate:.4f}  IC95 [{ic_rej[0]:.4f}, {ic_rej[1]:.4f}]  '
      f'théorie {th_rej:.4f}  théorie dans l\'IC : {contient(ic_rej, th_rej)}')

# 3) Pages blanches sans back-up : approximation
LAM3, KS3, KF3 = 2.5, 10, 3
mc_b = run_monte_carlo(WaterfallSimulator(lambda_=LAM3, mu_exec=2.0, num_servers=2, mu_dispatch=3.0,
                                          ks=KS3, kf=KF3), DUREE_VALID, B=B, base_seed=0)
lam_eff = LAM3 * (1 - mmck_blocking(2, KS3, LAM3 / 2.0))
th_blank = mmck_blocking(1, KF3, lam_eff / 3.0)
ic_b = confidence_interval([s.blank_rate for s in mc_b.replications])
print('\n--- Pages blanches sans back-up (approximation M/M/1/kf) ---')
print(f'Blanches simulé {mc_b.mean_blank_rate:.4f}  IC95 [{ic_b[0]:.4f}, {ic_b[1]:.4f}]  '
      f'approximation {th_blank:.4f}  écart relatif {abs(th_blank - mc_b.mean_blank_rate) / mc_b.mean_blank_rate:.1%}')
```

    --- Files infinies (λ=1.5, µ=2, K=3, µ_dispatch=3) ---
    E[T]  simulé 1.1763  IC95 [1.1729, 1.1797]  théorie 1.1765  théorie dans l'IC : oui
    Lq    simulé 0.5144  IC95 [0.5098, 0.5189]  théorie 0.5147  théorie dans l'IC : oui
    
    --- Étape 1 finie (λ=2.5, µ=2, K=2, ks=5) ---
    Refus simulé 0.0475  IC95 [0.0469, 0.0480]  théorie 0.0475  théorie dans l'IC : oui
    
    --- Pages blanches sans back-up (approximation M/M/1/kf) ---
    Blanches simulé 0.1841  IC95 [0.1833, 0.1848]  approximation 0.1849  écart relatif 0.5%
    

### Analyse de la validation

- **Là où la théorie est exacte, elle tombe dans l'IC 95 % de la simulation** : E[T] 1,1763 simulé contre 1,1765 théorique, tags en attente 0,514 contre 0,515, taux de refus 0,0475 contre 0,0475.
- **Pages blanches** : l'approximation M/M/1/kf est à 0,5 % de la simulation. Elle n'est pas exacte car la sortie d'une file finie n'est plus poissonnienne.
- **Loi de Little avec back-up** : elle est vérifiée par un test automatique (`test_littles_law_holds_with_backup`). Ce test a révélé un défaut corrigé : les tags du stock de back-up n'étaient pas comptés dans N.

Le simulateur retrouve la théorie partout où elle existe. Les résultats sur le back-up, qui n'a pas de formule fermée, reposent sur le même code validé.

---
# Cas 1 - Waterfall

Le modèle Waterfall représente la moulinette comme deux files séquentielles :

```
Étudiants (λ) ──→ [File exec, cap ks, K serveurs] ──→ [File dispatch, cap kf, 1 serveur] ──→ Résultat
```

- **Étape 1** : M/M/K(/ks) - K runners exécutent les test-suites
- **Étape 2** : M/M/1(/kf) - un seul serveur envoie les résultats vers le front

## Cas 1.1 - Files infinies

**Hypothèse** : files sans capacité limite (ks = kf = ∞).  
On analyse le comportement du temps de séjour en fonction du nombre de serveurs K et du taux d'arrivée λ.


```python
# Paramètres de référence
MU_EXEC     = 2.0   # taux de service exécution (par serveur)
MU_DISPATCH = 3.0   # taux de service dispatch
DURATION    = 20_000

# Balayage sur K (nb de serveurs d'exécution) pour λ fixé
lambda_ref = 1.5
K_values   = [1, 2, 3, 4, 5]

results_K = {}
for K in K_values:
    sim = WaterfallSimulator(lambda_=lambda_ref, mu_exec=MU_EXEC,
                             num_servers=K, mu_dispatch=MU_DISPATCH)
    mc  = run_monte_carlo(sim, DURATION, B=B, base_seed=0)
    results_K[K] = mc

means = [results_K[K].mean_sojourn for K in K_values]
ci_lo = [results_K[K].ci_low       for K in K_values]
ci_hi = [results_K[K].ci_high      for K in K_values]
errs  = [(m-l, h-m) for m,l,h in zip(means, ci_lo, ci_hi)]

fig, ax = plt.subplots(figsize=(7,4))
ax.errorbar(K_values, means,
            yerr=[[e[0] for e in errs],[e[1] for e in errs]],
            fmt='o-', capsize=5)
ax.set_xlabel('Nombre de serveurs K')
ax.set_ylabel('Temps de séjour moyen E[T]')
ax.set_title(f'Waterfall (files ∞) - E[T] vs K  (λ={lambda_ref}, µ_exec={MU_EXEC})')
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()

print('K  |  E[T]    |  IC 95%')
print('---|---------|------------------')
for K in K_values:
    mc = results_K[K]
    print(f'{K:2d} |  {mc.mean_sojourn:.4f}  |  [{mc.ci_low:.4f}, {mc.ci_high:.4f}]')
```


    
![png](output_13_0.png)
    


    K  |  E[T]    |  IC 95%
    ---|---------|------------------
     1 |  2.6528  |  [2.6258, 2.6798]
     2 |  1.2457  |  [1.2417, 1.2497]
     3 |  1.1763  |  [1.1729, 1.1797]
     4 |  1.1667  |  [1.1634, 1.1700]
     5 |  1.1650  |  [1.1620, 1.1680]
    

### Analyse 1.1

Le graphe ci-dessus montre la décroissance du temps de séjour moyen quand K augmente. Le gain marginal diminue au-delà de K=3 : c'est le goulot d'étranglement qui se déplace de l'étape d'exécution vers l'étape de dispatch.

**Condition de stabilité** : pour chaque configuration, on doit vérifier ρ_exec = λ/(K·µ_exec) < 1 et ρ_dispatch = λ_sortie/µ_dispatch < 1. Avec µ_dispatch = 3.0 et λ_sortie ≈ λ, la stabilité de l'étape 2 impose λ < 3.0, ce qui est satisfait ici.


```python
# Balayage sur λ pour K=2 fixé - seuil de stabilité
K_ref    = 2
lambdas  = np.linspace(0.5, 3.8, 15)
means_lam, ci_lo_lam, ci_hi_lam = [], [], []

for lam in lambdas:
    sim = WaterfallSimulator(lambda_=lam, mu_exec=MU_EXEC,
                             num_servers=K_ref, mu_dispatch=MU_DISPATCH)
    mc  = run_monte_carlo(sim, DURATION, B=B, base_seed=0)
    means_lam.append(mc.mean_sojourn)
    ci_lo_lam.append(mc.ci_low)
    ci_hi_lam.append(mc.ci_high)

fig, ax = plt.subplots(figsize=(7,4))
ax.fill_between(lambdas, ci_lo_lam, ci_hi_lam, alpha=0.3, label='IC 95%')
ax.plot(lambdas, means_lam, 'o-', label='E[T] observé')
ax.axvline(K_ref * MU_EXEC, color='red', linestyle='--',
           label=f'ρ_exec=1 (λ={K_ref*MU_EXEC})')
ax.axvline(MU_DISPATCH, color='orange', linestyle='--',
           label=f'ρ_dispatch=1 (λ={MU_DISPATCH})')
ax.set_xlabel('Taux d\'arrivée λ')
ax.set_ylabel('E[T]')
ax.set_title(f'Waterfall (files ∞) - E[T] vs λ  (K={K_ref})')
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()
```


    
![png](output_15_0.png)
    


### Analyse 1.1 (suite)

Le temps de séjour croît rapidement à l'approche du seuil de stabilité de l'étape de dispatch (λ → µ_dispatch = 3.0). Au-delà, le système diverge. L'IC 95% s'élargit fortement dans cette zone, reflétant l'instabilité croissante.

**Recommandation** : pour une expérience utilisateur acceptable, maintenir λ < 0.8 · min(K·µ_exec, µ_dispatch).

## Transition : pourquoi passer de files infinies à des files finies

Le modèle 1.1 (files infinies) sert de **référence théorique**. Il ne répond pas à toutes les exigences du système réel, d'où le passage au modèle 1.2.

| Exigence | Files infinies (1.1) | Files finies (1.2) |
|---|---|---|
| Disposer de formules exactes pour valider le simulateur | oui (M/M/c, tandem) | en partie (M/M/c/K sur l'étape 1) |
| Rester stable quand ρ ≥ 1 (rafales) | non : la file diverge et E[T] n'a plus de sens | oui : la file est bornée et le surplus est rejeté |
| Mesurer ce que perd l'étudiant | non : personne ne perd rien, tout attend | oui : refus et pages blanches |
| Borner la mémoire et les ressources | non | oui |

La forge n'a pas de limite de taille de file globale, mais elle limite chaque étudiant (quota de soumissions et nombre de soumissions en cours : 1 % des tags refusés en 2026). Les files finies du modèle reprennent l'idée d'une protection du système en cas de surcharge, avec un mécanisme différent (file pleine plutôt que quota par étudiant).

## Cas 1.2 - Files finies (ks, kf)

Avec une augmentation significative du nombre d'étudiants, les files infinies deviennent irréalistes.  
On introduit ks (capacité de la file d'exécution) et kf (capacité de la file de dispatch).

- Si la file d'exécution est pleine lors d'un push-tag : **refus** (message d'erreur à l'étudiant)
- Si la file de dispatch est pleine à la fin d'une exécution : **page blanche** (retour vide)

### Page blanche et refus : ce que c'est concrètement

| | **Refus** | **Page blanche** |
|---|---|---|
| Où | À l'entrée : la file d'exécution est pleine (ks) | À la sortie : le test a tourné mais la file de dispatch est pleine (kf) et le back-up n'a pas pris le résultat |
| Ce que voit l'étudiant | Un message d'erreur immédiat. Il sait que son tag n'a pas été testé et peut le repousser | Aucun résultat ou un résultat vide, sans erreur. Il peut croire que ses tests ont échoué |
| Coût pour le système | Aucun CPU consommé | Une exécution complète consommée pour rien |
| Taux dans le code | refusés / arrivées | pages blanches / tags admis (arrivées moins refus) |
| Équivalent dans la forge | Tags refusés avant exécution (quota, trop de soumissions en cours) : 1 % | Non mesuré (le renvoi du résultat n'est pas conservé) |

**La différence** : un refus est un échec **visible et bon marché**, une page blanche est un échec **silencieux et coûteux**. Les deux taux n'ont pas le même dénominateur et ne s'additionnent pas.


```python
# Impact de ks et kf sur les taux de refus et de page blanche
LAMBDA_HIGH = 2.5
K_SIM       = 2
ks_values   = [2, 5, 10, 20, 50]
kf_values   = [2, 5, 10, 20, 50]

# Balayage sur ks, kf fixé
rej_rates, blank_rates = [], []
KF_FIXED = 10

for ks in ks_values:
    sim = WaterfallSimulator(lambda_=LAMBDA_HIGH, mu_exec=MU_EXEC,
                             num_servers=K_SIM, mu_dispatch=MU_DISPATCH,
                             ks=ks, kf=KF_FIXED)
    mc = run_monte_carlo(sim, DURATION, B=B, base_seed=0)
    rej_rates.append(mc.mean_rejection_rate)
    blank_rates.append(mc.mean_blank_rate)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(ks_values, rej_rates, 'o-', color='steelblue')
axes[0].set_xlabel('Capacité ks (file exécution)')
axes[0].set_ylabel('Taux de refus')
axes[0].set_title(f'Taux de refus vs ks  (kf={KF_FIXED}, λ={LAMBDA_HIGH})')
axes[0].grid(True, alpha=0.4)

axes[1].plot(ks_values, blank_rates, 'o-', color='firebrick')
axes[1].set_xlabel('Capacité ks (file exécution)')
axes[1].set_ylabel('Taux de pages blanches')
axes[1].set_title(f'Taux de pages blanches vs ks  (kf={KF_FIXED}, λ={LAMBDA_HIGH})')
axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.show()

print('ks | Taux refus | Taux page blanche')
print('---|-----------|-------------------')
for ks, r, b in zip(ks_values, rej_rates, blank_rates):
    print(f'{ks:3d} |   {r:.4f}   |      {b:.4f}')
```


    
![png](output_20_0.png)
    


    ks | Taux refus | Taux page blanche
    ---|-----------|-------------------
      2 |   0.2574   |      0.0007
      5 |   0.0474   |      0.0164
     10 |   0.0042   |      0.0290
     20 |   0.0001   |      0.0311
     50 |   0.0000   |      0.0311
    

### Analyse 1.2

**Taux de refus** : il décroît quand ks augmente - une file plus grande absorbe les pics d'arrivée. Au-delà de ks≈20, le gain est marginal car la saturation se déplace vers les serveurs.

**Taux de pages blanches** : il augmente avec ks puis plafonne (0,07 % à ks = 2, 1,6 % à ks = 5, 2,9 % à ks = 10, 3,1 % à partir de ks = 20). Une file d'exécution plus grande laisse passer plus de tags vers l'étape 2, dont la capacité kf est fixée. Le plafond de 3,1 % est celui de l'étape 2 seule (M/M/1/10 avec ρ ≈ 0,83). Réduire les refus en agrandissant ks déplace donc le problème vers les pages blanches.

**Risque utilisateur** : un taux de refus élevé dégrade directement l'expérience (l'étudiant doit retenter manuellement). Un taux de pages blanches élevé est plus insidieux : l'étudiant pense que le moulinettage s'est passé, mais n'a pas de retour.

**Recommandation** : dimensionner kf en priorité (goulot d'étranglement de sortie), puis ks en fonction du pic d'arrivée observé.

## Cas 1.3 - Mécanisme de back-up

Un back-up des résultats est mis en place **en amont de l'envoi vers la file de dispatch**.

- **Back-up systématique** (`backup_prob=1.0`) : chaque résultat est sauvegardé avant de tenter l'insertion dans la file de dispatch. Si la file est pleine, le résultat attend dans le back-up jusqu'à ce qu'un slot se libère → **pages blanches éliminées**.
- **Back-up aléatoire** (`0 < backup_prob < 1`) : seule une fraction des résultats est sauvegardée. Les autres restent exposés à la perte si kf est plein.


```python
KS, KF = 10, 3  # files finies, kf petit pour forcer des pages blanches
probs   = [0.0, 0.25, 0.5, 0.75, 1.0]

blank_by_prob = []
sojourn_by_prob = []

for p in probs:
    sim = WaterfallSimulator(lambda_=LAMBDA_HIGH, mu_exec=MU_EXEC,
                             num_servers=K_SIM, mu_dispatch=MU_DISPATCH,
                             ks=KS, kf=KF, backup_prob=p)
    mc = run_monte_carlo(sim, DURATION, B=B, base_seed=0)
    blank_by_prob.append(mc.mean_blank_rate)
    sojourn_by_prob.append(mc.mean_sojourn)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(probs, blank_by_prob, 'o-', color='firebrick')
axes[0].set_xlabel('Probabilité de back-up')
axes[0].set_ylabel('Taux de pages blanches')
axes[0].set_title('Effet du back-up sur les pages blanches')
axes[0].grid(True, alpha=0.4)

axes[1].plot(probs, sojourn_by_prob, 'o-', color='steelblue')
axes[1].set_xlabel('Probabilité de back-up')
axes[1].set_ylabel('E[T] moyen')
axes[1].set_title('Effet du back-up sur le temps de séjour')
axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.show()
```


    
![png](output_23_0.png)
    


### Analyse 1.3

**Effet sur les pages blanches** : le back-up systématique (p=1) les élimine complètement. Le back-up aléatoire les réduit presque linéairement en p, mais un peu moins que proportionnellement (18,4 % à p = 0 et 6,4 % à p = 0,75, alors que la proportionnalité donnerait 4,6 %) : les résultats sauvegardés occupent l'étape 2 et gênent les suivants. Sans back-up (p=0), les pages blanches sont maximales.

**Coût en temps de séjour** : le back-up augmente le temps de séjour des résultats sauvegardés, car ils doivent attendre un slot dans la file de dispatch. Le back-up systématique donne le temps de séjour le plus élevé - c'est le prix à payer pour la fiabilité.

**Problèmes potentiels du back-up systématique** :
1. **Mémoire** : le back-up peut accumuler un grand nombre de résultats si kf est chroniquement saturé, provoquant une surconsommation mémoire.
2. **Latence accrue** : les résultats en attente dans le back-up augmentent le temps de séjour perçu par l'étudiant.
3. **Pression sur le dispatch** : le back-up peut surcharger le serveur de dispatch à la réouverture, créant un effet de burst.

**Avantage du back-up aléatoire** : il offre un compromis - réduit les pages blanches sans systématiquement augmenter la latence. Utile quand kf est légèrement sous-dimensionné (pics ponctuels).

**Recommandation** : utiliser le back-up systématique uniquement si kf est suffisamment dimensionné pour éviter une accumulation infinie. Sinon, le back-up aléatoire avec p ≈ 0,75 offre un bon équilibre : il supprime environ les deux tiers des pages blanches (18,4 % à 6,4 %) pour un E[T] en hausse de 48 %, contre 107 % à p = 1 (mesures de l'analyse suivante, λ = 2,5, K = 2, ks = 10, kf = 3).

### Analyse 1.3 (suite) - On fait varier p : deux métriques qui s'opposent

Ici **seule la probabilité de back-up p varie** ; tout le reste est fixé (λ, µ, K, ks, kf). Trois indicateurs sont suivis, dont le **nombre moyen de tags en attente** (étape 1, étape 2 et stock de back-up).


```python
probs = [0.0, 0.25, 0.5, 0.75, 1.0]
res_p = {}
for p in probs:
    sim = WaterfallSimulator(lambda_=LAMBDA_HIGH, mu_exec=MU_EXEC, num_servers=K_SIM,
                             mu_dispatch=MU_DISPATCH, ks=KS, kf=KF, backup_prob=p)
    res_p[p] = run_monte_carlo(sim, DURATION, B=B, base_seed=0)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(probs, [res_p[p].mean_blank_rate for p in probs], 'o-', color='firebrick')
axes[0].set_ylabel('Taux de pages blanches')
errs = [(res_p[p].mean_sojourn - res_p[p].ci_low, res_p[p].ci_high - res_p[p].mean_sojourn) for p in probs]
axes[1].errorbar(probs, [res_p[p].mean_sojourn for p in probs], yerr=np.array(errs).T,
                 fmt='o-', color='steelblue', capsize=3)
axes[1].set_ylabel('Temps de séjour moyen E[T]')
axes[2].plot(probs, [res_p[p].mean_queue_length for p in probs], 'o-', color='darkorange')
axes[2].set_ylabel('Nombre moyen de tags en attente')
for ax in axes:
    ax.set_xlabel('Probabilité de back-up p')
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(f"{'p':>5} {'blanches':>9} {'E[T]':>8} {'tags en attente':>16}")
for p in probs:
    r = res_p[p]
    print(f'{p:5.2f} {r.mean_blank_rate:9.4f} {r.mean_sojourn:8.3f} {r.mean_queue_length:16.3f}')
```


    
![png](output_26_0.png)
    


        p  blanches     E[T]  tags en attente
     0.00    0.1841    1.304            1.327
     0.25    0.1481    1.422            1.590
     0.50    0.1105    1.606            2.017
     0.75    0.0635    1.935            2.799
     1.00    0.0000    2.705            4.662
    

### Analyse : pourquoi le temps moyen augmente avec p

| p | pages blanches | E[T] | tags en attente |
|---|---|---|---|
| 0 | 18,4 % | 1,30 | 1,3 |
| 0,5 | 11,1 % | 1,61 | 2,0 |
| 1 | 0 % | 2,71 | 4,7 |

**Deux métriques s'opposent, et c'est attendu.** E[T] est calculé sur tous les tags admis, pages blanches comprises.

- Une page blanche quitte le système dès la fin de son exécution : son temps de séjour est **court**, mais l'étudiant ne reçoit rien.
- Avec le back-up, ce même tag attend une place à l'étape 2 : son temps de séjour **s'allonge**, et il reçoit son résultat.
- Les tags sauvegardés occupent aussi l'étape 2 et retardent les tags suivants. Le nombre de tags en attente est multiplié par 3,5 entre p = 0 et p = 1.

Augmenter p remplace donc des séjours courts mais ratés par des séjours longs mais réussis. Une hausse de E[T] ne signifie pas ici un service moins bon.

**Aléatoire ou systématique ? (question du sujet)**

- *Avantages du back-up aléatoire* : il garde en moyenne moins de tags en attente (2,8 à p = 0,75 contre 4,7 à p = 1) et il coûte moins de stockage et d'écritures, puisque seule une fraction des résultats bloqués est sauvegardée (ce dernier point est un raisonnement, non mesuré ici). Il évite aussi que tous les résultats bloqués reviennent d'un coup vers l'étape 2.
- *Son défaut* : un résultat bloqué et non sauvegardé est perdu, même si l'étape 2 se libérait un instant plus tard.
- *Le back-up systématique* supprime les pages blanches, mais son stock n'a pas de limite : si l'étape 2 reste saturée, il grossit sans fin.

Aucun des deux n'est satisfaisant, d'où le modèle suivant.

## Cas 1.3 bis - Un modèle voisin : le stock de back-up borné

**Problème constaté** : avec le back-up, on gagne sur les pages blanches mais on perd sur le temps de séjour, et le stock de back-up peut grossir sans limite.

**Modification proposée** (même trajectoire, même cascade) : on borne le stock de back-up à `backup_capacity` résultats. Si le stock est plein, le résultat devient une page blanche. Le paramètre donne un **réglage continu** entre deux extrêmes :

- `backup_capacity = 0` : pas de back-up (maximum de pages blanches, minimum de temps de séjour) ;
- `backup_capacity = ∞` : back-up systématique non borné (aucune page blanche, temps de séjour maximal).

On compare cette courbe à celle du back-up aléatoire (p variable). À taux de pages blanches égal, le meilleur modèle est celui qui a le plus faible temps de séjour et le moins de tags en attente.


```python
capacites = [0, 1, 2, 5, 10, 20, None]
res_c = {}
for cap in capacites:
    sim = WaterfallSimulator(lambda_=LAMBDA_HIGH, mu_exec=MU_EXEC, num_servers=K_SIM,
                             mu_dispatch=MU_DISPATCH, ks=KS, kf=KF,
                             backup_prob=1.0, backup_capacity=cap)
    res_c[cap] = run_monte_carlo(sim, DURATION, B=B, base_seed=0)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, metrique, etiquette in [(axes[0], 'mean_sojourn', 'Temps de séjour moyen E[T]'),
                                (axes[1], 'mean_queue_length', 'Nombre moyen de tags en attente')]:
    x_p = [res_p[p].mean_blank_rate for p in probs]
    y_p = [getattr(res_p[p], metrique) for p in probs]
    x_c = [res_c[c].mean_blank_rate for c in capacites]
    y_c = [getattr(res_c[c], metrique) for c in capacites]
    ax.plot(x_p, y_p, 'o-', color='grey', label='back-up aléatoire (p varie)')
    ax.plot(x_c, y_c, 's-', color='firebrick', label='stock borné (p = 1, capacité varie)')
    for p, x, y in zip(probs, x_p, y_p):
        ax.annotate(f'p={p:g}', (x, y), textcoords='offset points', xytext=(5, 5), fontsize=8, color='grey')
    for c, x, y in zip(capacites, x_c, y_c):
        ax.annotate('∞' if c is None else f'cap={c}', (x, y), textcoords='offset points',
                    xytext=(5, -12), fontsize=8, color='firebrick')
    ax.set_xlabel('Taux de pages blanches')
    ax.set_ylabel(etiquette)
    ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout()
plt.show()

print(f"{'capacité':>9} {'blanches':>9} {'E[T]':>8} {'tags en attente':>16}")
for c in capacites:
    r = res_c[c]
    print(f"{'∞' if c is None else c:>9} {r.mean_blank_rate:9.4f} {r.mean_sojourn:8.3f} {r.mean_queue_length:16.3f}")
```


    
![png](output_29_0.png)
    


     capacité  blanches     E[T]  tags en attente
            0    0.1839    1.304            1.327
            1    0.1317    1.450            1.646
            2    0.0979    1.583            1.951
            5    0.0451    1.922            2.747
           10    0.0152    2.301            3.670
           20    0.0019    2.613            4.435
            ∞    0.0000    2.705            4.662
    

### Analyse 1.3 bis

**Le stock borné domine le back-up aléatoire** : sa courbe est sous celle du back-up aléatoire sur toute la plage, pour E[T] comme pour les tags en attente.

| Configuration | pages blanches | E[T] | tags en attente |
|---|---|---|---|
| aléatoire, p = 0,5 | 11,1 % | 1,61 | 2,02 |
| stock borné, capacité 2 | 9,8 % | 1,58 | 1,95 |
| aléatoire, p = 0,75 | 6,4 % | 1,94 | 2,80 |
| stock borné, capacité 5 | 4,5 % | 1,92 | 2,75 |

**Pourquoi** : le back-up aléatoire choisit les résultats perdus au hasard. Le stock borné ne perd un résultat que lorsque le stock est déjà plein, c'est-à-dire précisément le résultat qui aurait attendu le plus longtemps.

**Recommandation** : back-up systématique avec un stock borné. Avec une capacité de 10, on garde 1,5 % de pages blanches pour un E[T] en hausse de 76 %, contre 107 % avec un stock non borné, et la mémoire utilisée est bornée par construction. Le choix de la capacité dépend du coût relatif d'une page blanche et d'une attente.

## Cas 1.4 - Temps de séjour moyen et variance empirique


```python
# Configuration de référence avec back-up systématique
sim_ref = WaterfallSimulator(
    lambda_=1.5, mu_exec=MU_EXEC, num_servers=3,
    mu_dispatch=MU_DISPATCH, ks=20, kf=10, backup_prob=1.0
)

mc_ref = run_monte_carlo(sim_ref, DURATION, B=B, base_seed=0)

sojourns_all = []
variances    = []
for rep in mc_ref.replications:
    variances.append(rep.variance_sojourn)

mean_var = np.mean(variances)
ci_var   = confidence_interval(variances)

print('=== Temps de séjour (B=50 réplications) ===')
print(f'E[T] moyen             : {mc_ref.mean_sojourn:.4f}')
print(f'IC 95% sur E[T]        : [{mc_ref.ci_low:.4f}, {mc_ref.ci_high:.4f}]')
print(f'Écart-type inter-rép.  : {mc_ref.std_sojourn:.4f}')
print()
print('=== Variance empirique intra-simulation ===')
print(f'Var[T] moyenne         : {mean_var:.4f}')
print(f'IC 95% sur Var[T]      : [{ci_var[0]:.4f}, {ci_var[1]:.4f}]')

# Distribution des temps de séjour sur une réplication longue
r_long = sim_ref.run(duration=100_000, seed=SEED)
st = r_long.sojourn_times

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(st, bins=60, density=True, alpha=0.7, color='steelblue', label='Distribution observée')
ax.axvline(np.mean(st), color='red', linestyle='--', label=f'E[T]={np.mean(st):.2f}')
ax.set_xlabel('Temps de séjour T')
ax.set_ylabel('Densité')
ax.set_title('Distribution du temps de séjour - Waterfall (cas 1.4)')
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()
```

    === Temps de séjour (B=50 réplications) ===
    E[T] moyen             : 1.1764
    IC 95% sur E[T]        : [1.1728, 1.1799]
    Écart-type inter-rép.  : 0.0125
    
    === Variance empirique intra-simulation ===
    Var[T] moyenne         : 0.7079
    IC 95% sur Var[T]      : [0.6983, 0.7176]
    


    
![png](output_32_1.png)
    


### Analyse 1.4

La distribution du temps de séjour est asymétrique (queue lourde à droite), typique des files d'attente M/M/K. La variance élevée signifie que certains étudiants subissent des temps d'attente très supérieurs à la moyenne - c'est un risque d'expérience utilisateur dégradée.

L'IC 95% sur la variance (calculé par Monte Carlo) quantifie l'incertitude de notre estimation. Une variance élevée plaide pour l'ajout de serveurs ou la réduction de λ plutôt que pour l'augmentation seule de ks/kf.

## Cas 1.5 - Calibrage sur la forge : 10 workers et 3 workers de pic

On passe en **secondes** et on utilise les paramètres mesurés : 10 workers de base, 3 workers supplémentaires en cas de pic, un débit par worker de `3 / 17 s` (3 jobs en parallèle, 17 s d'exécution moyenne). Le renvoi du résultat (non mesuré) est supposé rapide : 50 résultats par seconde.

**Règle de pic** : les 3 workers supplémentaires s'activent quand la file d'attente atteint un seuil (20 jobs) et s'éteignent quand elle est vide. Dans le code : `peak_servers=3, peak_threshold=20`.

**Étape 1 : le régime stationnaire.** Si l'on prend le taux d'arrivée moyen, M/M/c prédit-il les 59 s d'attente mesurées ?


```python
SLOTS   = forge.slots_per_worker
mu_slot = 1.0 / forge.mean_exec_s

charges = {
    'moyenne (35 jours)':        forge.mean_arrival_rate_per_s,
    'heure chargée (p95)':       hourly_arrival_rate_per_s(PERIODE, 0.95),
    'heure très chargée (p99)':  hourly_arrival_rate_per_s(PERIODE, 0.99),
    'pic étudiants (10 min)':    taux_etu_min / 60,
    'relance massive (10 min)':  taux_rel_min / 60,
}

print(f'Attente observée (Little, toute la moulinette) : {forge.mean_wait_s:.0f} s\n')
print(f"{'charge':28} {'λ (jobs/s)':>10} {'ρ (10 w.)':>10} {'10 workers':>12} {'13 workers':>12}")
for nom, lam in charges.items():
    cellules = []
    for c in (10, 13):
        try:
            cellules.append(f'{mmc_mean_wait(c, lam, MU_W):10.2f} s')
        except ValueError:
            cellules.append('instable')
    print(f'{nom:28} {lam:10.3f} {lam / (10 * MU_W):10.2f} {cellules[0]:>12} {cellules[1]:>12}')
```

    Attente observée (Little, toute la moulinette) : 59 s
    
    charge                       λ (jobs/s)  ρ (10 w.)   10 workers   13 workers
    moyenne (35 jours)                0.063       0.04       0.00 s       0.00 s
    heure chargée (p95)               0.395       0.22       0.00 s       0.00 s
    heure très chargée (p99)          0.790       0.45       0.02 s       0.00 s
    pic étudiants (10 min)            2.222       1.26     instable      14.42 s
    relance massive (10 min)          3.380       1.92     instable     instable
    

**Étape 2 : les rafales.** Le régime stationnaire ne voit pas les rafales. On simule donc les deux rafales de 10 minutes de la figure des données, en partant d'un système vide :

- le **pic des étudiants** (pushes) ;
- la **relance massive** (jobs relancés sans push, par exemple après la correction d'une test-suite).

Scénarios comparés : 10 workers, 13 workers fixes, 10 workers plus 3 workers de pic (seuil de 20 jobs en attente).


```python
DUREE_RAFALE = 600
scenarios = {
    '10 workers':       dict(num_servers=10),
    '13 workers fixes': dict(num_servers=13),
    '10 + 3 de pic':    dict(num_servers=10, peak_servers=3, peak_threshold=20),
}
rafales = {'Pic étudiants': taux_etu_min / 60, 'Relance massive': taux_rel_min / 60}

res_r = {}
for nom_r, lam in rafales.items():
    for nom_s, kw in scenarios.items():
        sim = WaterfallSimulator(lambda_=lam, mu_exec=MU_W, mu_dispatch=50.0, **kw)
        res_r[nom_r, nom_s] = run_monte_carlo(sim, DUREE_RAFALE, B=B, base_seed=0)

def attente(r):   # séjour moins service moins renvoi
    return r.mean_sojourn - 1.0 / MU_W - 1.0 / 50.0

print(f"{'rafale':16} {'scénario':18} {'attente moyenne':>16} {'tags en attente':>16} {'utilisation':>12}")
for (nom_r, nom_s), r in res_r.items():
    print(f'{nom_r:16} {nom_s:18} {attente(r):14.1f} s {r.mean_queue_length:16.1f} {r.mean_utilization:12.2f}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
x = np.arange(len(rafales))
largeur = 0.27
couleurs = ['grey', 'seagreen', 'steelblue']
for k, (nom_s, couleur) in enumerate(zip(scenarios, couleurs)):
    axes[0].bar(x + (k - 1) * largeur, [attente(res_r[n, nom_s]) for n in rafales],
                largeur, label=nom_s, color=couleur)
    axes[1].bar(x + (k - 1) * largeur, [res_r[n, nom_s].mean_queue_length for n in rafales],
                largeur, label=nom_s, color=couleur)
axes[0].set_ylabel('Attente moyenne en file (s)')
axes[1].set_ylabel('Nombre moyen de tags en attente')
for ax in axes:
    ax.set_xticks(x, list(rafales))
    ax.grid(axis='y', alpha=0.3)
axes[0].axhline(forge.mean_wait_s, color='firebrick', ls='--', label=f'attente observée ({forge.mean_wait_s:.0f} s)')
axes[0].legend(fontsize=9)
plt.tight_layout()
plt.show()
```

    rafale           scénario            attente moyenne  tags en attente  utilisation
    Pic étudiants    10 workers                   62.1 s            139.9         0.99
    Pic étudiants    13 workers fixes              6.2 s             13.9         0.95
    Pic étudiants    10 + 3 de pic                11.4 s             25.6         0.99
    Relance massive  10 workers                  139.1 s            479.0         1.00
    Relance massive  13 workers fixes             94.8 s            326.6         0.99
    Relance massive  10 + 3 de pic                95.8 s            328.2         1.00
    


    
![png](output_37_1.png)
    


### Analyse 1.5

**Le régime moyen n'explique pas l'attente observée.** Avec 10 workers, ρ vaut 0,04 en moyenne et 0,45 pendant une heure très chargée (p99). M/M/c prédit alors une attente quasi nulle, loin des 59 s mesurées.

**Les rafales l'expliquent.** Le pic des étudiants (133 pushes par minute pendant 10 minutes) dépasse la capacité de 10 workers (ρ = 1,26) mais pas celle de 13 (ρ = 0,97).

| Pic des étudiants | attente moyenne | tags en attente |
|---|---|---|
| 10 workers | 62 s | 140 |
| 13 workers fixes | 6 s | 14 |
| 10 + 3 de pic (seuil 20) | 11 s | 26 |

Avec 10 workers, le modèle donne 62 s, du même ordre que les 59 s observées. La comparaison reste un ordre de grandeur : les 59 s sont une moyenne sur toute la période, estimée par la loi de Little. Le rejeu des arrivées réelles (Cas 1.6) montre de plus que ce modèle sous-estime la file aux heures chargées : ces attentes sont optimistes.

**Les 3 workers de pic suffisent pour les étudiants.** Le seuil de 20 coûte 5 s d'attente par rapport à 13 workers fixes, car les workers supplémentaires ne démarrent qu'une fois la file à 20. En échange, 3 VM restent libres le reste du temps.

**La relance massive est un autre problème.** 2 464 jobs relancés en 12 minutes, sans aucun push, donnent ρ = 1,48 même avec 13 workers : environ 95 s d'attente et plus de 300 tags en attente. Ajouter des workers ne suffit pas. Il vaut mieux étaler la relance par lots, ou lui donner une priorité plus basse que les pushes des étudiants (lien avec le Cas 2 et les priorités).

**Limites du modèle** : arrivées poissonniennes à taux constant pendant la rafale, service exponentiel de moyenne 17 s, un worker vu comme un serveur de débit 3/17 job/s, système vide au début de la rafale.

### Proposition : enquête sur l'attente acceptable

Le modèle mesure une attente, mais il ne dit pas à partir de quand elle devient frustrante. Une enquête courte auprès des étudiants permettrait de fixer un objectif chiffré :

1. Au bout de combien de temps après un push l'attente devient-elle gênante ? (30 s, 1 min, 2 min, 5 min, plus)
2. Préférez-vous un refus immédiat, ou une attente plus longue avec un résultat garanti ?
3. Quand avez-vous le plus attendu ? (veille de rendu, piscine, nuit)

La question 1 donne l'attente cible, qui sert à régler le seuil d'activation des workers de pic. La question 2 tranche le compromis entre pages blanches et temps de séjour.

## Cas 1.6 - Rejeu des arrivées réelles : notre file contre la file mesurée

Jusqu'ici, la forge ne servait qu'à régler des paramètres. Ici, on **rejoue les arrivées réelles** de la piscine 2026 dans le simulateur, minute par minute, et on compare le nombre moyen de jobs en attente par heure avec celui mesuré (`queue_avg`, supervision Prometheus).

**Construction des arrivées** : le fichier par minute masque les valeurs de 1 à 4 (comptées 0). On complète chaque heure jusqu'à son total exact (`arrivals_per_hour`) en ajoutant les jobs manquants dans des minutes vides de cette heure, puis on tire les instants au hasard dans chaque minute. Les 191 640 jobs et toutes les rafales observées sont conservés.

**Modèle** : 10 workers de débit 3/17 job/s, sans serveur de pic, étape 2 rapide. La file comparée est celle de l'étape 1, comme dans l'ordonnanceur réel.

**Données mesurées** : `queue_avg` n'existe que pour 431 heures sur 840 (du 10 au 27 septembre).


```python
# REJEU_REEL
from ero2.forge import hourly_queue_avg, reconstruct_arrival_times
from scipy.stats import spearmanr

D_PERIODE  = 840 * 3600
B_REJEU    = 6
obs_brut   = hourly_queue_avg(PERIODE)

series = {}
for n_workers in (7, 8, 9, 10):
    runs = []
    for b in range(B_REJEU):
        t = reconstruct_arrival_times(PERIODE, seed=b)
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=MU_W, num_servers=n_workers, mu_dispatch=50.0,
                                 arrival_times=t, sample_interval=3600.0)
        runs.append(sim.run(D_PERIODE, seed=b).s1_waiting_series)
    series[n_workers] = np.array(runs)

# Alignement : la valeur de supervision datée T décrit l'heure qui précède T.
# Preuve : la corrélation avec la simulation est quasi nulle sans décalage et forte avec un décalage d'une heure.
sim10 = series[10].mean(axis=0)
print('Décalage (h) | corrélation de Pearson avec la file simulée (10 workers)')
for lag in (0, 1, 2):
    o = obs_brut[lag:]
    s = sim10[:len(sim10) - lag]
    ok = np.isfinite(o)
    print(f'{lag:12d} | {np.corrcoef(o[ok], s[ok])[0, 1]:6.2f}')

obs = obs_brut[1:]                   # file mesurée de l'heure h, datée h+1
ok  = np.isfinite(obs)
heures = np.arange(len(obs))

print(f'\nHeures comparées : {ok.sum()}   (file mesurée moyenne : {obs[ok].mean():.2f}, maximum : {obs[ok].max():.0f})\n')
print(f"{'workers':>8} {'file moy.':>10} {'rapport':>8} {'Pearson':>8} {'Spearman':>9} {'heures>10':>10} {'pic':>6}")
for n_workers, runs in series.items():
    m = runs.mean(axis=0)[:-1]
    print(f'{n_workers:8d} {m[ok].mean():10.2f} {m[ok].sum() / obs[ok].sum():8.2f} '
          f'{np.corrcoef(m[ok], obs[ok])[0, 1]:8.2f} {spearmanr(m[ok], obs[ok])[0]:9.2f} '
          f'{int((m[ok] > 10).sum()):10d} {m[ok].max():6.0f}')
print(f"{'mesuré':>8} {obs[ok].mean():10.2f} {1.0:8.2f} {'':>8} {'':>9} {int((obs[ok] > 10).sum()):10d} {obs[ok].max():6.0f}")

m10  = series[10].mean(axis=0)[:-1]
lo10 = series[10].min(axis=0)[:-1]
hi10 = series[10].max(axis=0)[:-1]
debut, fin = np.flatnonzero(ok)[[0, -1]]
sel = slice(debut, fin + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
x = heures[sel] / 24.0                # jours depuis le 24 août
axes[0].fill_between(x, lo10[sel], hi10[sel], color='firebrick', alpha=0.25, label='simulation (min-max des réplications)')
axes[0].plot(x, m10[sel], color='firebrick', lw=1.2, label='simulation, 10 workers')
axes[0].plot(x[ok[sel]], obs[sel][ok[sel]], 'k.', ms=4, label='mesuré (supervision)')
axes[0].set_yscale('symlog', linthresh=10)
axes[0].set_xlabel('Jours depuis le 24 août 2026')
axes[0].set_ylabel('Jobs en attente (moyenne horaire)')
axes[0].set_title('Même forme, file simulée plus petite')
axes[0].legend(fontsize=8, loc='upper left')
axes[0].grid(alpha=0.3)

axes[1].plot(obs[ok], m10[ok], 'o', color='steelblue', ms=4, alpha=0.7)
lim = max(obs[ok].max(), m10[ok].max()) * 1.3
axes[1].plot([0, lim], [0, lim], 'k--', lw=1, label='simulation = mesure')
axes[1].set_xscale('symlog', linthresh=10)
axes[1].set_yscale('symlog', linthresh=10)
axes[1].set_xlabel('File mesurée (jobs en attente)')
axes[1].set_ylabel('File simulée (10 workers)')
axes[1].set_title('Heure par heure')
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

    Décalage (h) | corrélation de Pearson avec la file simulée (10 workers)
               0 |   0.04
               1 |   0.89
               2 |   0.08
    
    Heures comparées : 431   (file mesurée moyenne : 4.48, maximum : 607)
    
     workers  file moy.  rapport  Pearson  Spearman  heures>10    pic
           7       3.46     0.77     0.90      0.82         10    836
           8       2.69     0.60     0.90      0.80          9    680
           9       2.13     0.48     0.90      0.74          8    531
          10       1.70     0.38     0.89      0.68          5    440
      mesuré       4.48     1.00                            17    607
    


    
![png](output_40_1.png)
    


### Analyse 1.6

**Ce qui concorde.** Avec un décalage d'une heure, la corrélation entre file simulée et file mesurée est de 0,89 (0,04 sans décalage, 0,08 avec deux heures). Le simulateur place les grands pics aux bons moments : la relance du 10 septembre (23 h 48), la rafale du 21 septembre (16 h) et les pics des jours 26, 30, 31 et 35 de la figure. Le décalage s'explique ainsi : la valeur de supervision datée T décrit l'heure qui précède T (par exemple 0 pour l'heure de 3 521 arrivées, 607 pour l'heure suivante). C'est une déduction à partir des données, non une information documentée.

**Ce qui ne concorde pas.**

| 10 workers | file moyenne | heures avec plus de 10 jobs en attente | pic |
|---|---|---|---|
| mesuré | 4,48 | 17 | 607 |
| simulé | 1,70 (38 %) | 5 | 440 |

- Le modèle **sous-estime la file**. Plusieurs retards mesurés de 60 à 250 jobs n'ont aucun équivalent simulé (points sur l'axe horizontal du nuage), par exemple le 18 septembre avec 739 arrivées dans l'heure et 180 jobs en attente. Le coefficient de Pearson (0,89) est tiré par quelques très grands pics ; la corrélation de rang (Spearman) est de 0,68.
- **Aucune capacité unique ne règle à la fois la moyenne et le pic.** Avec 7 workers la file moyenne monte à 3,46 (77 % de la mesure), mais le pic simulé atteint 836, au-dessus des 607 mesurés. Le désaccord n'est donc pas un simple facteur d'échelle.

**Une piste d'explication, observée dans les données.** Pendant les heures de retard, le nombre moyen de jobs en cours mesuré n'est que de 4 à 12 (20 au plus), alors que 9 ou 10 workers à 3 jobs offriraient 27 à 30 places. Le vrai système ne sature pas sa capacité théorique quand la file grossit. Causes possibles, que nous n'avons pas vérifiées : jobs plus lourds pendant les rafales (2 jobs par worker pour 3 ou 4 CPU), récupération des jobs par les workers à raison d'une demande par seconde, workers indisponibles (9 en ligne au lieu de 10 pendant la relance du 10 septembre).

**Conséquence pour nos conclusions.** Nos attentes simulées du Cas 1.5 sont **optimistes** : le vrai système est plus lent que `10 workers × 3 jobs × 17 s` quand il est chargé. La recommandation « 10 + 3 workers de pic suffisent » est donc à lire comme une borne basse. Les limites du modèle sont : service exponentiel, capacité constante, une seule classe de jobs, instants d'arrivée tirés au hasard dans chaque minute.

## Synthèse du Cas 1 : plages de paramètres acceptables

**Seuils retenus** (à confirmer par l'enquête sur l'attente) : refus < 1 %, pages blanches < 1 %, attente moyenne < 60 s. Les cas 1.1 à 1.4 sont en unités abstraites (µ_exec = 2, µ_dispatch = 3) : seuls le cas 1.5 et les taux sont comparables à ces seuils.

| Paramètre | Ce qu'on observe | Plage acceptable |
|---|---|---|
| **K** (stabilité) | Stable si λ < K·µ_exec et λ < µ_dispatch. À λ = 1,5 : E[T] = 2,65 (K = 1), 1,25 (K = 2), 1,18 (K = 3), 1,165 (K = 5) | K = 2 ou 3 (ρ_exec = 0,38 ou 0,25). Au-delà de 3, le goulot est l'étape 2 |
| **ks** | Refus : 25,7 % (ks = 2), 4,7 % (5), 0,42 % (10), 0,01 % (20) | ks ≥ 10 pour λ = 2,5 et K = 2 (ρ_exec = 0,63) |
| **kf**, sans back-up | Pages blanches (formule M/M/1/kf, approximation validée à 0,5 % pour ks = 10) : 18,5 % (kf = 3), 9,9 % (5), 3,0 % (10), 1,3 % (14), 0,9 % (16) | kf ≥ 16 environ. Estimation prudente à confirmer par simulation, non simulée ici |
| **ks et kf ensemble** | Agrandir ks seul fait monter les pages blanches de 0,07 % à 3,1 % | Dimensionner kf d'abord. ks = 2 donne peu de pages blanches mais 25,7 % de refus |
| **Back-up** (kf = 3, sous-dimensionné) | Pages blanches 18,4 % (p = 0), 6,4 % (p = 0,75), 0 % (p = 1) ; E[T] 1,30, 1,94, 2,71 | Aucun p < 1 n'atteint 1 %. Le stock borné atteint 0,19 % avec une capacité de 20 (E[T] = 2,61, soit le double de p = 0) |
| **Variance** (K = 3, λ = 1,5, back-up systématique) | E[T] = 1,176 ; Var[T] = 0,708, IC 95 % [0,698 ; 0,718] ; écart-type 0,84, soit 72 % de la moyenne | Variance élevée : prévoir une marge sur K plutôt que de viser E[T] seul |
| **Forge** (cas 1.5, secondes) | Pic des étudiants : 62 s (10 workers), 6 s (13 fixes), 11 s (10 + 3 de pic). Relance massive : 95 à 139 s dans les trois cas | 10 + 3 workers de pic suffit pour les étudiants dans le modèle. Le rejeu réel (Cas 1.6) montre que le modèle est optimiste (file moyenne simulée à 38 % de la mesure) : borne basse. La relance massive dépasse 60 s quelle que soit la configuration : l'étaler ou la mettre en priorité basse |

**Aucune réduction des pages blanches n'est gratuite** : les tags attendent soit dans une file de dispatch plus grande (kf), soit dans le stock de back-up. À taux de pages blanches égal, nous n'avons comparé que le back-up aléatoire au stock borné (le stock borné gagne). Comparer ces deux options à un kf plus grand reste à faire.

### Risques côté expérience utilisateur

- **Refus** : visible, sans coût CPU, l'étudiant peut repousser son tag. Un taux élevé le pousse à insister (effet non simulé ici).
- **Page blanche** : silencieuse et coûteuse (le test a tourné pour rien). L'étudiant peut croire que son code échoue. À garder sous 1 %.
- **Back-up systématique** : plus aucune page blanche, mais l'attente double dans notre configuration et le stock n'est pas borné.
- **Variance** : un écart-type de 72 % de la moyenne signifie que certains étudiants attendent bien plus que la moyenne annoncée.

**Limites** : ks et kf n'existent pas tels quels dans la forge (file globale sans limite, refus par quota). Les plages de ks et kf valent pour le modèle, pas comme préconisation pour la moulinette réelle.

---
# Cas 2 - Channels and Dams

On étend le modèle Waterfall avec deux populations d'étudiants qui partagent la même infrastructure :

| Population | λ   | µ_exec | Profil |
|---|---|---|---|
| ING        | 3.0 | 2.0    | Arrivées fréquentes, test-suites courtes |
| PREPA      | 0.5 | 0.5    | Arrivées rares, test-suites longues |

Les deux populations partagent K serveurs d'exécution et un seul serveur de dispatch.

## Cas 2.1 - Variations de temps de séjour par population


```python
CD_BASE = dict(
    lambda_ing=3.0, mu_ing=2.0,
    lambda_prepa=0.5, mu_prepa=0.5,
    num_servers=5, mu_dispatch=6.0,
)

sim_cd = ChannelsDamsSimulator(**CD_BASE)
r_cd   = sim_cd.run(duration=50_000, seed=SEED)

means_pop = r_cd.per_population_mean_sojourn
sojourn_ing   = r_cd.per_population_sojourn.get('ING',   [])
sojourn_prepa = r_cd.per_population_sojourn.get('PREPA', [])

print(f'E[T] ING   : {means_pop["ING"]:.4f}')
print(f'E[T] PREPA : {means_pop["PREPA"]:.4f}')
f = r_cd.fairness()
print(f'Gini  : {f["gini"]:.4f}  (0=équité parfaite)')
print(f'Jain  : {f["jain"]:.4f}  (1=équité parfaite)')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, st, label, color in [
    (axes[0], sojourn_ing,   'ING',   'steelblue'),
    (axes[1], sojourn_prepa, 'PREPA', 'darkorange'),
]:
    ax.hist(st, bins=50, density=True, alpha=0.7, color=color)
    ax.axvline(np.mean(st), color='red', linestyle='--',
               label=f'E[T]={np.mean(st):.2f}')
    ax.set_title(f'Distribution T - {label}')
    ax.set_xlabel('Temps de séjour')
    ax.set_ylabel('Densité')
    ax.legend()
    ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()
```

    E[T] ING   : 0.9500
    E[T] PREPA : 2.4461
    Gini  : 0.2203  (0=équité parfaite)
    Jain  : 0.8375  (1=équité parfaite)
    


    
![png](output_45_1.png)
    


### Analyse 2.1

La population PREPA a un temps de séjour nettement plus élevé qu'ING en raison de son temps de service plus long (1/µ_prepa = 2s vs 1/µ_ing = 0.5s). La population ING, plus nombreuse, occupe davantage les serveurs, ce qui rallonge également l'attente de PREPA.

L'indice de Gini > 0 et Jain < 1 confirment une inéquité entre les deux populations. Cette inéquité est intrinsèque au modèle partagé sans mécanisme de priorité.

## Cas 2.2 - Porte de blocage pour ING

Un blocage cyclique est introduit : la moulinette est **ouverte pendant tb**, puis **fermée pendant tb/2**, etc.  
Pendant la fermeture, toutes les arrivées sont rejetées.


```python
tb_values = [2.0, 5.0, 10.0, 20.0]

results_gate = {}
for tb in tb_values:
    sim = ChannelsDamsSimulator(**CD_BASE, gate_tb=tb)
    mc  = run_monte_carlo(sim, duration=20_000, B=B, base_seed=0)
    results_gate[tb] = mc

# Référence sans porte
sim_no_gate = ChannelsDamsSimulator(**CD_BASE, gate_tb=None)
mc_no_gate  = run_monte_carlo(sim_no_gate, duration=20_000, B=B, base_seed=0)

print(f'Sans porte : E[T]={mc_no_gate.mean_sojourn:.4f}, ')
print(f'            taux refus={mc_no_gate.mean_rejection_rate:.4f}')
print()
print('tb    | E[T]   | IC 95%                  | Taux refus')
print('------|--------|-------------------------|------------')
for tb in tb_values:
    mc = results_gate[tb]
    print(f'{tb:5.1f} | {mc.mean_sojourn:.4f} | [{mc.ci_low:.4f}, {mc.ci_high:.4f}] | {mc.mean_rejection_rate:.4f}')
```

    Sans porte : E[T]=1.1646, 
                taux refus=0.0000
    
    tb    | E[T]   | IC 95%                  | Taux refus
    ------|--------|-------------------------|------------
      2.0 | 1.0161 | [1.0143, 1.0178] | 0.3326
      5.0 | 1.0641 | [1.0622, 1.0660] | 0.3332
     10.0 | 1.1033 | [1.1010, 1.1057] | 0.3332
     20.0 | 1.1335 | [1.1306, 1.1364] | 0.3328
    


```python
# Comparaison CRN : sans porte vs avec porte (tb=5)
sim_gate = ChannelsDamsSimulator(**CD_BASE, gate_tb=5.0)
crn = run_crn(sim_no_gate, sim_gate, duration=20_000, B=B, base_seed=0)

print('=== Comparaison CRN : sans porte vs porte (tb=5) ===')
print(f'Δ moyen      : {crn.mean_diff:.4f}')
print(f'IC 95% (Δ)   : [{crn.ci_low:.4f}, {crn.ci_high:.4f}]')
print(f'Cohen\'s d    : {crn.cohen_d:.4f}')
print(f'Significatif : {crn.significant}')

# Interprétation Cohen's d
d = abs(crn.cohen_d)
if   d < 0.2: interp = 'négligeable'
elif d < 0.5: interp = 'petit'
elif d < 0.8: interp = 'moyen'
else:         interp = 'large'
print(f'Taille d\'effet : {interp}')

# Visualisation des différences D_b
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(crn.differences, bins=15, color='steelblue', alpha=0.7, edgecolor='white')
ax.axvline(0, color='red', linestyle='--', label='0 (aucune différence)')
ax.axvline(crn.ci_low,  color='orange', linestyle=':', label='IC 95%')
ax.axvline(crn.ci_high, color='orange', linestyle=':')
ax.set_xlabel('D_b = E[T]_porte − E[T]_sans_porte')
ax.set_ylabel('Fréquence')
ax.set_title('Distribution des différences CRN (tb=5)')
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()
```

    === Comparaison CRN : sans porte vs porte (tb=5) ===
    Δ moyen      : -0.1005
    IC 95% (Δ)   : [-0.1031, -0.0979]
    Cohen's d    : -13.6456
    Significatif : True
    Taille d'effet : large
    


    
![png](output_49_1.png)
    


### Analyse 2.2

La porte de blocage réduit le temps de séjour des jobs qui passent, en diminuant la congestion. Cependant, elle introduit un taux de rejet significatif - les arrivées pendant la période fermée sont perdues.

La comparaison CRN permet de quantifier cette différence avec précision. Quand 0 ∉ IC₉₅%(Δ), la différence est statistiquement significative. Le Cohen's d indique l'ampleur pratique.

**Trade-off** : tb court (2s) → beaucoup de cycles, fort taux de rejet, faible réduction du temps de séjour. tb long (20s) → peu de cycles, faible taux de rejet, mais la congestion s'accumule pendant les phases ouvertes.

**Recommandation** : tb ≈ 5–10s offre un bon équilibre pour les paramètres choisis.

## Cas 2.3 - Architecture alternative : file à priorités

On propose un **système à deux files séparées avec priorité non-préemptive pour PREPA**.  
Modélisation : file ING et file PREPA séparées; le prochain job servi est le premier de la file PREPA si elle est non vide, sinon le premier de la file ING.

On compare ce modèle (simulé par un Waterfall avec λ_eff réduit pour ING) contre le modèle avec porte, par CRN.


```python
# Proxy pour l'architecture à priorités :
# PREPA prioritaire ≈ réduire le λ_eff de ING par un facteur de charge
# (simulation exacte d'une file à priorités dépasse le scope du cours,
#  mais on peut comparer trois scénarios via CRN)

scenarios = {
    'Sans porte'    : ChannelsDamsSimulator(**CD_BASE, gate_tb=None),
    'Porte tb=5'    : ChannelsDamsSimulator(**CD_BASE, gate_tb=5.0),
    'Porte tb=10'   : ChannelsDamsSimulator(**CD_BASE, gate_tb=10.0),
    'Plus de serveurs (K=8)' : ChannelsDamsSimulator(**{**CD_BASE, 'num_servers': 8}),
}

print('Scénario               | E[T]   | IC 95%                  | Rejet  | Gini   | Jain')
print('-----------------------|--------|-------------------------|--------|--------|------')

scenario_means = {}
for name, sim in scenarios.items():
    r  = sim.run(duration=50_000, seed=SEED)
    mc = run_monte_carlo(sim, duration=10_000, B=B, base_seed=0)
    f  = r.fairness()
    scenario_means[name] = mc.mean_sojourn
    print(f'{name:<23} | {mc.mean_sojourn:.4f} | [{mc.ci_low:.4f}, {mc.ci_high:.4f}] | '
          f'{mc.mean_rejection_rate:.4f} | {f["gini"]:.4f} | {f["jain"]:.4f}')
```

    Scénario               | E[T]   | IC 95%                  | Rejet  | Gini   | Jain
    -----------------------|--------|-------------------------|--------|--------|------
    Sans porte              | 1.1670 | [1.1634, 1.1707] | 0.0000 | 0.2203 | 0.8375
    Porte tb=5              | 1.0655 | [1.0626, 1.0685] | 0.3332 | 0.2325 | 0.8223
    Porte tb=10             | 1.1055 | [1.1016, 1.1094] | 0.3329 | 0.2249 | 0.8317
    Plus de serveurs (K=8)  | 1.1157 | [1.1126, 1.1188] | 0.0000 | 0.2247 | 0.8319
    


```python
# Frontier de Pareto : (taux de rejet, E[T]) par scénario
pareto_data = []
for name, sim in scenarios.items():
    mc = run_monte_carlo(sim, duration=10_000, B=B, base_seed=0)
    pareto_data.append((name, mc.mean_rejection_rate, mc.mean_sojourn))

fig, ax = plt.subplots(figsize=(8, 5))
for name, rej, soj in pareto_data:
    ax.scatter(rej, soj, s=100, zorder=5)
    ax.annotate(name, (rej, soj), textcoords='offset points',
                xytext=(5, 5), fontsize=9)

ax.set_xlabel('Taux de rejet')
ax.set_ylabel('Temps de séjour moyen E[T]')
ax.set_title('Frontière de Pareto - compromis rejet / temps de séjour')
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()
```


    
![png](output_53_0.png)
    


### Analyse 2.3 - Recommandation finale

Le graphe de Pareto permet de comparer les scénarios sur deux dimensions antagonistes :

- **Sans porte** : temps de séjour le plus élevé, zéro rejet - système le plus généreux mais le plus congestionné.
- **Porte tb=5 ou 10** : réduction du temps de séjour au prix d'un taux de rejet non nul.
- **Plus de serveurs (K=8)** : réduction du temps de séjour **sans rejet** - solution Pareto-dominante si le coût des serveurs supplémentaires est acceptable.

**Architecture recommandée** pour minimiser le temps de séjour des deux populations :

> Augmenter K (nombre de serveurs d'exécution) est la solution Pareto-dominante : elle réduit E[T] pour les deux populations sans introduire de rejet ni d'inéquité. La porte de blocage est un palliatif quand l'ajout de serveurs n'est pas possible (contrainte matérielle).

Si la contrainte est budgétaire, une **file à priorités non-préemptive** pour PREPA (hors scope de ce simulateur) réduirait l'inéquité Gini/Jain sans augmenter le nombre de serveurs, au prix d'un allongement du temps de séjour d'ING.

---
## Synthèse générale

| Cas | Paramètre critique | Métrique clé | Recommandation |
|---|---|---|---|
| 1.1 | K, λ | E[T], stabilité | K ≥ 3 pour λ=1.5 ; garder λ < 0.8·µ_dispatch |
| 1.2 | ks, kf | taux refus, pages blanches | Dimensionner kf en priorité |
| 1.3 | backup_prob | blank_rate, E[T] | p=1 si mémoire suffisante, p≈0.7 sinon |
| 1.4 | - | Var[T] | Variance élevée → ajouter serveurs |
| 2.1 | - | Gini, Jain | Inéquité intrinsèque sans mécanisme de priorité |
| 2.2 | tb | E[T], rejet | tb≈5-10s ; surveiller le taux de rejet |
| 2.3 | K | Pareto (rejet, E[T]) | K=8 Pareto-dominant ; file à priorités si budget contraint |
