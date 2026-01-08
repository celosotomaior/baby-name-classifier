"""
Naive Bayes Baby Name Classifier

Core machine learning logic extracted from notebook.
Implements character-level hashing features and Naive Bayes classification.
"""

import numpy as np
from typing import Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)


def hashfeatures(baby: str, d: int = 2056, FIX: int = 4) -> np.ndarray:
    """
    Convert a baby name to a binary feature vector using hashed character features.
    
    Args:
        baby: Baby name string to convert to features
        d: Dimension of feature vector output
        FIX: Number of prefix/suffix chunks to extract and hash
        
    Returns:
        Binary feature vector of length d
    """
    v = np.zeros(d)
    
    for m in range(1, FIX + 1):
        # Prefix: first m characters + ">"
        prefix = baby[:m] + ">"
        P = hash(prefix) % d
        v[P] = 1
        
        # Suffix: "<" + last m characters
        suffix = "<" + baby[-m:]
        S = hash(suffix) % d
        v[S] = 1
    
    return v


def name2features(names: List[str], d: int = 2056, FIX: int = 4) -> np.ndarray:
    """
    Convert a list of names to feature matrix.
    
    Args:
        names: List of baby names
        d: Dimension of each feature vector
        FIX: Number of prefix/suffix chunks
        
    Returns:
        Feature matrix of shape (n, d) where n = len(names)
    """
    n = len(names)
    X = np.zeros((n, d))
    
    for i, name in enumerate(names):
        X[i, :] = hashfeatures(name, d, FIX)
    
    return X


def naivebayesPY(X: np.ndarray, Y: np.ndarray) -> Tuple[float, float]:
    """
    Compute class priors P(y=1) and P(y=-1).
    
    Args:
        X: Feature matrix (n, d) - not actually used, kept for API consistency
        Y: Labels (n,) with values -1 or +1
        
    Returns:
        (pos, neg): P(y=1), P(y=-1)
    """
    # Plus-one smoothing to avoid division by zero
    Y = np.concatenate([Y, [-1, 1]])
    
    pos = np.mean(Y == 1)
    neg = np.mean(Y == -1)
    
    return pos, neg


def naivebayesPXY(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute conditional probabilities P(x_alpha = 1 | y).
    
    Args:
        X: Feature matrix (n, d)
        Y: Labels (n,) with values -1 or +1
        
    Returns:
        (posprob, negprob): Each is a vector of length d
            posprob[i] = P(feature i = 1 | y = 1)
            negprob[i] = P(feature i = 1 | y = -1)
    """
    n, d = X.shape
    
    # Plus-one smoothing: add one positive and one negative example
    # with all features set to 1, and all features set to 0
    X = np.concatenate([X, np.ones((2, d)), np.zeros((2, d))])
    Y = np.concatenate([Y, [-1, 1, -1, 1]])
    
    # Compute mean feature values for each class
    posprob = np.mean(X[Y == 1], axis=0)
    negprob = np.mean(X[Y == -1], axis=0)
    
    return posprob, negprob


def loglikelihood(posprob: np.ndarray, negprob: np.ndarray, 
                  X_test: np.ndarray, Y_test: np.ndarray) -> np.ndarray:
    """
    Compute log-likelihood of test data given model parameters.
    
    Args:
        posprob: P(x_alpha = 1 | y = 1) for each feature alpha
        negprob: P(x_alpha = 1 | y = -1) for each feature alpha
        X_test: Test feature matrix (n, d)
        Y_test: Test labels (n,)
        
    Returns:
        Log-likelihood for each sample (n,)
    """
    # Compute log probabilities
    log_pos_1 = np.log(posprob)
    log_pos_0 = np.log(1.0 - posprob)
    
    log_neg_1 = np.log(negprob)
    log_neg_0 = np.log(1.0 - negprob)
    
    # For each sample, compute log P(x | y=1) and log P(x | y=-1)
    LL_pos = X_test @ log_pos_1 + (1.0 - X_test) @ log_pos_0
    LL_neg = X_test @ log_neg_1 + (1.0 - X_test) @ log_neg_0
    
    # Return the appropriate likelihood based on true label
    loglikelihood = np.where(Y_test == 1, LL_pos, LL_neg)
    
    return loglikelihood


def naivebayes_pred(pos: float, neg: float, posprob: np.ndarray, 
                    negprob: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Predict labels for test data using Naive Bayes classifier.
    
    Args:
        pos: Prior probability P(y=1)
        neg: Prior probability P(y=-1)
        posprob: Conditional probabilities P(x_alpha = 1 | y = 1)
        negprob: Conditional probabilities P(x_alpha = 1 | y = -1)
        X_test: Test feature matrix (n, d)
        
    Returns:
        Predicted labels (n,) with values -1 or +1
    """
    n = X_test.shape[0]
    
    # Compute log-likelihoods for both classes
    Y_all_pos = np.ones(n)
    LL_pos = loglikelihood(posprob, negprob, X_test, Y_all_pos)
    
    Y_all_neg = -np.ones(n)
    LL_neg = loglikelihood(posprob, negprob, X_test, Y_all_neg)
    
    # Add log priors (MAP estimation)
    eps = 1e-12
    pos = np.clip(pos, eps, 1.0)
    neg = np.clip(neg, eps, 1.0)
    
    score_pos = LL_pos + np.log(pos)
    score_neg = LL_neg + np.log(neg)
    
    # Predict based on which score is higher
    preds = np.where(score_pos > score_neg, 1, -1)
    
    return preds


def compute_confidence(pos: float, neg: float, posprob: np.ndarray,
                       negprob: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute prediction probabilities using log-sum-exp trick for numerical stability.
    
    Args:
        pos: Prior probability P(y=1)
        neg: Prior probability P(y=-1)
        posprob: Conditional probabilities P(x_alpha = 1 | y = 1)
        negprob: Conditional probabilities P(x_alpha = 1 | y = -1)
        X_test: Test feature matrix (n, d)
        
    Returns:
        (p_girl, p_boy, score_girl, score_boy) for each sample
    """
    n = X_test.shape[0]
    
    # Compute log scores
    Y_all_pos = np.ones(n)
    LL_pos = loglikelihood(posprob, negprob, X_test, Y_all_pos)
    
    Y_all_neg = -np.ones(n)
    LL_neg = loglikelihood(posprob, negprob, X_test, Y_all_neg)
    
    eps = 1e-12
    pos = np.clip(pos, eps, 1.0)
    neg = np.clip(neg, eps, 1.0)
    
    score_boy = LL_pos + np.log(pos)   # y=1 is boy
    score_girl = LL_neg + np.log(neg)  # y=-1 is girl
    
    # Use log-sum-exp trick for numerical stability
    # P(y=c|x) = exp(score_c) / (exp(score_boy) + exp(score_girl))
    #          = exp(score_c - max) / (exp(score_boy - max) + exp(score_girl - max))
    max_score = np.maximum(score_boy, score_girl)
    
    exp_boy = np.exp(score_boy - max_score)
    exp_girl = np.exp(score_girl - max_score)
    
    normalizer = exp_boy + exp_girl
    
    p_boy = exp_boy / normalizer
    p_girl = exp_girl / normalizer
    
    return p_girl, p_boy, score_girl, score_boy


class BabyNameClassifier:
    """
    Production-ready Naive Bayes classifier for baby names.
    
    Encapsulates all training and prediction logic.
    """
    
    def __init__(self, d: int = 2056, FIX: int = 4):
        """
        Initialize classifier with feature parameters.
        
        Args:
            d: Feature vector dimension
            FIX: Number of prefix/suffix chunks to hash
        """
        self.d = d
        self.FIX = FIX
        
        # Model parameters (set after training)
        self.pos_prior = None
        self.neg_prior = None
        self.posprob = None
        self.negprob = None
        self.is_trained = False
    
    def train(self, girl_names: List[str], boy_names: List[str]) -> None:
        """
        Train the classifier on lists of girl and boy names.
        
        Args:
            girl_names: List of names labeled as girls (y=-1)
            boy_names: List of names labeled as boys (y=+1)
        """
        logger.info(f"Training on {len(girl_names)} girl names and {len(boy_names)} boy names")
        
        # Convert names to features
        X_girls = name2features(girl_names, d=self.d, FIX=self.FIX)
        X_boys = name2features(boy_names, d=self.d, FIX=self.FIX)
        
        # Concatenate features and labels
        X = np.concatenate([X_girls, X_boys])
        Y = np.concatenate([-np.ones(len(girl_names)), np.ones(len(boy_names))])
        
        # Shuffle
        indices = np.random.permutation(len(Y))
        X = X[indices]
        Y = Y[indices]
        
        # Train Naive Bayes
        self.pos_prior, self.neg_prior = naivebayesPY(X, Y)
        self.posprob, self.negprob = naivebayesPXY(X, Y)
        
        self.is_trained = True
        logger.info(f"Training complete. Priors: P(boy)={self.pos_prior:.3f}, P(girl)={self.neg_prior:.3f}")
    
    def predict(self, names: List[str]) -> List[dict]:
        """
        Predict gender for a list of names with confidence scores.
        
        Args:
            names: List of baby names to classify
            
        Returns:
            List of predictions, each containing:
                - name: input name
                - label: "Boy" or "Girl"
                - confidence: max probability (0-1)
                - p_girl: probability of girl
                - p_boy: probability of boy
                - score_girl: log score for girl
                - score_boy: log score for boy
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        if not names:
            return []
        
        # Convert names to features
        X = name2features(names, d=self.d, FIX=self.FIX)
        
        # Get predictions
        preds = naivebayes_pred(self.pos_prior, self.neg_prior, 
                                self.posprob, self.negprob, X)
        
        # Get probabilities
        p_girl, p_boy, score_girl, score_boy = compute_confidence(
            self.pos_prior, self.neg_prior, self.posprob, self.negprob, X
        )
        
        # Format results
        results = []
        for i, name in enumerate(names):
            label = "Boy" if preds[i] == 1 else "Girl"
            confidence = max(p_boy[i], p_girl[i])
            
            results.append({
                "name": name,
                "label": label,
                "confidence": float(confidence),
                "p_girl": float(p_girl[i]),
                "p_boy": float(p_boy[i]),
                "score_girl": float(score_girl[i]),
                "score_boy": float(score_boy[i])
            })
        
        return results
    
    def save(self, filepath: str) -> None:
        """
        Save trained model parameters to file.
        
        Args:
            filepath: Path to save model (will be .npz file)
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        np.savez(
            filepath,
            d=self.d,
            FIX=self.FIX,
            pos_prior=self.pos_prior,
            neg_prior=self.neg_prior,
            posprob=self.posprob,
            negprob=self.negprob
        )
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """
        Load trained model parameters from file.
        
        Args:
            filepath: Path to model file (.npz)
        """
        data = np.load(filepath)
        
        self.d = int(data['d'])
        self.FIX = int(data['FIX'])
        self.pos_prior = float(data['pos_prior'])
        self.neg_prior = float(data['neg_prior'])
        self.posprob = data['posprob']
        self.negprob = data['negprob']
        
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
