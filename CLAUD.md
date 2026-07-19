# Overview
This is repository for training and using a neural network for classifying balfolk music.

In this genre each track is a specific dance.

A large subset of https://balfolk-db.eu can be made available for training and testing.

The goal is to feed a (part of a) track into the network and get back which dance it is.

The training data is a bit noisy. There probably are some mistakes in the track - dance classification.
Some track are just for listening and aren't a dance.
Some tracks contain a medley of several dances and some dances can consist of a suite containing several parts of a dance, or can contain each part separatly.