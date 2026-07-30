# Deep Learning

## Presentation

Ce projet est fait from scratch pour creer une petite librairie de deep learning en C++.
L idee est de separer le code propre de la librairie, les modeles exemple, et les tests.

## Structure du projet

- `core/` : contient la librairie principale `dl`.
- `core/include/dl/` : contient les headers publics de la librairie.
- `models/cnn/` : contient un exemple de modele CNN qui utilise la librairie.
- `tests/` : contient des tests simples sans bibliotheque externe.
- `CMakeLists.txt` : organise la compilation du projet depuis la racine.

## Idee generale

Je veux garder une architecture simple et claire.
La librairie contient les bases comme les tensors et les couches.
Les modeles viennent apres et utilisent cette librairie pour construire des reseaux plus complets.
Les tests servent a verifier que les parties de base fonctionnent bien sans dependance externe.

## Ce qui est prevu

- ajouter d autres couches de base
- ajouter d autres modeles comme MLP ou RNN
- garder les tests simples et autonomes

## Remarque

Tout le projet est ecrit a la main pour apprendre et comprendre la structure d un projet de deep learning en C++.

