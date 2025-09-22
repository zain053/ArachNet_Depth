# metrics/depth_metrics.py
"""
Depth metrics:
- mae, rmse, abs_rel
- log10_error: mean |log10(pred) - log10(gt)|
- silog: scale-invariant log RMSE
- delta1/2/3: % pixels where max(pred/gt, gt/pred) < 1.25^(1/2/3)
"""

import tensorflow as tf
_EPS = 1e-6

def mae(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred))

def rmse(y_true, y_pred):
    return tf.sqrt(tf.reduce_mean(tf.square(y_true - y_pred)))

def abs_rel(y_true, y_pred):
    denom = tf.maximum(y_true, _EPS)
    return tf.reduce_mean(tf.abs(y_true - y_pred) / denom)

def log10_error(y_true, y_pred):
    y_true = tf.maximum(y_true, _EPS)
    y_pred = tf.maximum(y_pred, _EPS)
    log10 = tf.math.log(10.0)
    return tf.reduce_mean(tf.abs(tf.math.log(y_pred)/log10 - tf.math.log(y_true)/log10))

def silog(y_true, y_pred):
    y_true = tf.maximum(y_true, _EPS)
    y_pred = tf.maximum(y_pred, _EPS)
    d = tf.math.log(y_pred) - tf.math.log(y_true)
    m1 = tf.reduce_mean(tf.square(d))
    m2 = tf.square(tf.reduce_mean(d))
    return tf.sqrt(tf.maximum(m1 - m2, 0.0))

def _delta_thresh(y_true, y_pred, thr):
    y_true = tf.maximum(y_true, _EPS)
    y_pred = tf.maximum(y_pred, _EPS)
    ratio = tf.maximum(y_true / y_pred, y_pred / y_true)
    return tf.reduce_mean(tf.cast(ratio < thr, tf.float32))

def delta1(y_true, y_pred): return _delta_thresh(y_true, y_pred, 1.25)
def delta2(y_true, y_pred): return _delta_thresh(y_true, y_pred, 1.25**2)
def delta3(y_true, y_pred): return _delta_thresh(y_true, y_pred, 1.25**3)
