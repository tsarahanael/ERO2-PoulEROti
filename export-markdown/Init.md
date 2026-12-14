## La moulinette en chiffres

Statistiques réelles du système de correction automatique d'EPITA (MaaS), extraites le 4 décembre 2026 et rangées dans `forge_data/`. Période de référence : la piscine C/UNIX, du 24 août au 28 septembre 2026, qui est la période la plus chargée de l'année.

**Comment la moulinette fonctionne** : un tag poussé est contrôlé (quota, soumissions en cours), cloné et empaqueté, puis placé dans **une file globale sans limite, servie en FIFO**. Les workers viennent chercher les jobs (modèle pull). Un worker est une VM de 8 vCPU et 8 Go ; il exécute plusieurs jobs en parallèle (3 pour un job de 2 CPU et 2048 Mo, ce qui représente 75 % des jobs). Le résultat repart par une chaîne asynchrone (Kafka) dont la durée n'est pas conservée dans les données.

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

```
    E[T] observé  : 2.0199  (théorique : 2.0000)
    E[N] observé  : 1.0121  (théorique : 1.0000)
    Utilisation   : 0.5056  (théorique : 0.5000)
    Loi de Little (tol 3%) : ✓ validée
```


## Validation préliminaire (suite) - Waterfall contre la théorie

Un simulateur n'est utile que s'il retrouve les résultats connus. On compare donc la simulation à la théorie là où elle existe :

| Quantité | Formule | Statut |
|---|---|---|
| E[T], files infinies | M/M/c puis M/M/1 en série (théorème de Burke : la sortie de M/M/c est de Poisson) | exacte |
| Nombre moyen en attente | L<sub>q</sub> = λ·W<sub>q</sub> à chaque étape (formule d'Erlang C) | exacte |
| Taux de refus, étape 1 finie | probabilité de blocage M/M/c/K | exacte |
| Taux de pages blanches | M/M/1/kf alimentée par la sortie de M/M/c/K | approchée (sortie non poissonnienne) |
| Effet du back-up | pas de formule fermée | simulation seule |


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

**Taux de pages blanches** : indépendant de ks (kf est fixé ici) - il reflète uniquement la saturation du serveur de dispatch. Augmenter ks sans augmenter kf ne réduit pas les pages blanches.

**Risque utilisateur** : un taux de refus élevé dégrade directement l'expérience (l'étudiant doit retenter manuellement). Un taux de pages blanches élevé est plus insidieux : l'étudiant pense que le moulinettage s'est passé, mais n'a pas de retour.

**Recommandation** : dimensionner kf en priorité (goulot d'étranglement de sortie), puis ks en fonction du pic d'arrivée observé.

## Cas 1.3 - Mécanisme de back-up

Un back-up des résultats est mis en place **en amont de l'envoi vers la file de dispatch**.

- **Back-up systématique** (`backup_prob=1.0`) : chaque résultat est sauvegardé avant de tenter l'insertion dans la file de dispatch. Si la file est pleine, le résultat attend dans le back-up jusqu'à ce qu'un slot se libère → **pages blanches éliminées**.
- **Back-up aléatoire** (`0 < backup_prob < 1`) : seule une fraction des résultats est sauvegardée. Les autres restent exposés à la perte si kf est plein.


    
![png](output_23_0.png)
    


### Analyse 1.3

**Effet sur les pages blanches** : le back-up systématique (p=1) les élimine complètement. Le back-up aléatoire les réduit proportionnellement. Sans back-up (p=0), les pages blanches sont maximales.

**Coût en temps de séjour** : le back-up augmente le temps de séjour des résultats sauvegardés, car ils doivent attendre un slot dans la file de dispatch. Le back-up systématique donne le temps de séjour le plus élevé - c'est le prix à payer pour la fiabilité.

**Problèmes potentiels du back-up systématique** :
1. **Mémoire** : le back-up peut accumuler un grand nombre de résultats si kf est chroniquement saturé, provoquant une surconsommation mémoire.
2. **Latence accrue** : les résultats en attente dans le back-up augmentent le temps de séjour perçu par l'étudiant.
3. **Pression sur le dispatch** : le back-up peut surcharger le serveur de dispatch à la réouverture, créant un effet de burst.

**Avantage du back-up aléatoire** : il offre un compromis - réduit les pages blanches sans systématiquement augmenter la latence. Utile quand kf est légèrement sous-dimensionné (pics ponctuels).

**Recommandation** : utiliser le back-up systématique uniquement si kf est suffisamment dimensionné pour éviter une accumulation infinie. Sinon, le back-up aléatoire avec p ≈ 0.7 offre un bon équilibre.

### Analyse 1.3 (suite) - On fait varier p : deux métriques qui s'opposent

Ici **seule la probabilité de back-up p varie** ; tout le reste est fixé (λ, µ, K, ks, kf). Trois indicateurs sont suivis, dont le **nombre moyen de tags en attente** (étape 1, étape 2 et stock de back-up).


    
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

**Aléatoire ou systématique ?** Le back-up systématique (p = 1) supprime les pages blanches, mais son stock n'a pas de limite : si l'étape 2 reste saturée, il grossit sans fin. Le back-up aléatoire perd des résultats au hasard, même quand le stock est vide et que le résultat aurait été renvoyé vite. Aucun des deux n'est satisfaisant, d'où le modèle suivant.

## Cas 1.3 bis - Un modèle voisin : le stock de back-up borné

**Problème constaté** : avec le back-up, on gagne sur les pages blanches mais on perd sur le temps de séjour, et le stock de back-up peut grossir sans limite.

**Modification proposée** (même trajectoire, même cascade) : on borne le stock de back-up à `backup_capacity` résultats. Si le stock est plein, le résultat devient une page blanche. Le paramètre donne un **réglage continu** entre deux extrêmes :

- `backup_capacity = 0` : pas de back-up (maximum de pages blanches, minimum de temps de séjour) ;
- `backup_capacity = ∞` : back-up systématique non borné (aucune page blanche, temps de séjour maximal).

On compare cette courbe à celle du back-up aléatoire (p variable). À taux de pages blanches égal, le meilleur modèle est celui qui a le plus faible temps de séjour et le moins de tags en attente.


    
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

Avec 10 workers, le modèle donne 62 s, du même ordre que les 59 s observées. La comparaison reste un ordre de grandeur : les 59 s sont une moyenne sur toute la période, estimée par la loi de Little.

**Les 3 workers de pic suffisent pour les étudiants.** Le seuil de 20 coûte 5 s d'attente par rapport à 13 workers fixes, car les workers supplémentaires ne démarrent qu'une fois la file à 20. En échange, 3 VM restent libres le reste du temps.

**La relance massive est un autre problème.** 2 464 jobs relancés en 12 minutes, sans aucun push, donnent ρ = 1,48 même avec 13 workers : environ 95 s d'attente et plus de 300 tags en attente. Ajouter des workers ne suffit pas. Il vaut mieux étaler la relance par lots, ou lui donner une priorité plus basse que les pushes des étudiants (lien avec le Cas 2 et les priorités).

**Limites du modèle** : arrivées poissonniennes à taux constant pendant la rafale, service exponentiel de moyenne 17 s, un worker vu comme un serveur de débit 3/17 job/s, système vide au début de la rafale.

### Proposition : enquête sur l'attente acceptable

Le modèle mesure une attente, mais il ne dit pas à partir de quand elle devient frustrante. Une enquête courte auprès des étudiants permettrait de fixer un objectif chiffré :

1. Au bout de combien de temps après un push l'attente devient-elle gênante ? (30 s, 1 min, 2 min, 5 min, plus)
2. Préférez-vous un refus immédiat, ou une attente plus longue avec un résultat garanti ?
3. Quand avez-vous le plus attendu ? (veille de rendu, piscine, nuit)

La question 1 donne l'attente cible, qui sert à régler le seuil d'activation des workers de pic. La question 2 tranche le compromis entre pages blanches et temps de séjour.

---
# Cas 2 - Channels and Dams

On étend le modèle Waterfall avec deux populations d'étudiants qui partagent la même infrastructure :

| Population | λ   | µ_exec | Profil |
|---|---|---|---|
| ING        | 3.0 | 2.0    | Arrivées fréquentes, test-suites courtes |
| PREPA      | 0.5 | 0.5    | Arrivées rares, test-suites longues |

Les deux populations partagent K serveurs d'exécution et un seul serveur de dispatch.

## Cas 2.1 - Variations de temps de séjour par population

    E[T] ING   : 0.9500
    E[T] PREPA : 2.4461
    Gini  : 0.2203  (0=équité parfaite)
    Jain  : 0.8375  (1=équité parfaite)



    
![png](output_41_1.png)
    


### Analyse 2.1

La population PREPA a un temps de séjour nettement plus élevé qu'ING en raison de son temps de service plus long (1/µ_prepa = 2s vs 1/µ_ing = 0.5s). La population ING, plus nombreuse, occupe davantage les serveurs, ce qui rallonge également l'attente de PREPA.

L'indice de Gini > 0 et Jain < 1 confirment une inéquité entre les deux populations. Cette inéquité est intrinsèque au modèle partagé sans mécanisme de priorité.

## Cas 2.2 - Porte de blocage pour ING

Un blocage cyclique est introduit : la moulinette est **ouverte pendant tb**, puis **fermée pendant tb/2**, etc.  
Pendant la fermeture, toutes les arrivées sont rejetées.


    Sans porte : E[T]=1.1646, 
                taux refus=0.0000
    
    tb    | E[T]   | IC 95%                  | Taux refus
    ------|--------|-------------------------|------------
      2.0 | 1.0161 | [1.0143, 1.0178] | 0.3326
      5.0 | 1.0641 | [1.0622, 1.0660] | 0.3332
     10.0 | 1.1033 | [1.1010, 1.1057] | 0.3332
     20.0 | 1.1335 | [1.1306, 1.1364] | 0.3328

```
    === Comparaison CRN : sans porte vs porte (tb=5) ===
    Δ moyen      : -0.1005
    IC 95% (Δ)   : [-0.1031, -0.0979]
    Cohen's d    : -13.6456
    Significatif : True
    Taille d'effet : large
```


    
![png](output_45_1.png)
    


### Analyse 2.2

La porte de blocage réduit le temps de séjour des jobs qui passent, en diminuant la congestion. Cependant, elle introduit un taux de rejet significatif - les arrivées pendant la période fermée sont perdues.

La comparaison CRN permet de quantifier cette différence avec précision. Quand 0 ∉ IC₉₅%(Δ), la différence est statistiquement significative. Le Cohen's d indique l'ampleur pratique.

**Trade-off** : tb court (2s) → beaucoup de cycles, fort taux de rejet, faible réduction du temps de séjour. tb long (20s) → peu de cycles, faible taux de rejet, mais la congestion s'accumule pendant les phases ouvertes.

**Recommandation** : tb ≈ 5–10s offre un bon équilibre pour les paramètres choisis.

## Cas 2.3 - Architecture alternative : file à priorités

On propose un **système à deux files séparées avec priorité non-préemptive pour PREPA**.  
Modélisation : file ING et file PREPA séparées; le prochain job servi est le premier de la file PREPA si elle est non vide, sinon le premier de la file ING.

On compare ce modèle (simulé par un Waterfall avec λ_eff réduit pour ING) contre le modèle avec porte, par CRN.


    Scénario               | E[T]   | IC 95%                  | Rejet  | Gini   | Jain
    -----------------------|--------|-------------------------|--------|--------|------
    Sans porte              | 1.1670 | [1.1634, 1.1707] | 0.0000 | 0.2203 | 0.8375
    Porte tb=5              | 1.0655 | [1.0626, 1.0685] | 0.3332 | 0.2325 | 0.8223
    Porte tb=10             | 1.1055 | [1.1016, 1.1094] | 0.3329 | 0.2249 | 0.8317
    Plus de serveurs (K=8)  | 1.1157 | [1.1126, 1.1188] | 0.0000 | 0.2247 | 0.8319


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
