# bilal-zafar-CS329E
Project respository for my Data Science class at UT CS329E. 

## Problem Statement

Steam hosts over 100 million user reviews across thousands of games. These reviews 
are a goldmine of player sentiment, but reading through them manually is not realistic 
at scale. Game developers, publishers, and analysts need a way to automatically 
understand what players are actually talking about and whether those themes differ 
between people who recommend a game and people who don't.

Additionally, for game developers/publishers, the steam reviews they receive drastically
effect the way the algorithm pushes their game out, as well as how much steam as a platform
will help subsidize things for the publisher. So understanding exactly what seems to be
the biggest cause of a positive/negative review more thoroughly has real incentive for
any game developer or publisher to have a clearer understanding of prior to publishing
on steam.

This project uses Latent Dirichlet Allocation (LDA) to answer a specific question:
**what are the dominant themes in Steam reviews, and do those themes differ 
significantly between positive and negative reviews?**

If we can show that certain topics are strongly associated with negative sentiment 
(like bugs or performance issues) while others skew positive (like story quality or 
overall praise), that gives developers actionable signal about what actually drives 
player satisfaction. It also demonstrates that unsupervised topic modeling can extract 
meaningful structure from noisy, informal user-generated text.

# 1. PROJECT DESCRIPTION

## Research Question
What are the dominant themes in Steam reviews, and how do they differ between 
positive and negative reviews?

## Model: Latent Dirichlet Allocation (LDA)
- Unsupervised topic modeling 
- Discovers hidden themes in text
- Libraries: gensim, nltk

## Dataset
- Source: Steam Reviews (Kaggle): https://www.kaggle.com/datasets/andrewmvd/steam-reviews/data
- Sample: 100,000 reviews (balanced 50/50)
- Features: review text, recommendation (positive/negative)
