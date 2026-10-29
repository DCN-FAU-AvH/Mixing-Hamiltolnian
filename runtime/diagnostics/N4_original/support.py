from pathlib import Path
import hashlib,json,math
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def arrsha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite_float': repr(value)}
    return value

def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def difference_metrics(base, plus, minus, slope, h):
    central = (plus-minus)/(2*h)
    positive = plus-base-h*slope
    negative = minus-base+h*slope
    floor = 64*np.finfo(float).eps*max(1., abs(base), abs(plus), abs(minus))
    strict_denominator = max(abs(central), abs(slope))
    return dict(h=h, Jbase=base, Jplus=plus, Jminus=minus, analytic_slope=slope,
                centered_difference=central, centered_absolute_error=abs(central-slope),
                centered_scaled_error=abs(central-slope)/max(1., abs(slope)),
                centered_scaled_error_note='max(1,abs(slope)) normalization is not a conventional relative error for small slopes',
                centered_strict_relative_error=abs(central-slope)/strict_denominator if strict_denominator > 0 else None,
                centered_strict_relative_denominator=strict_denominator,
                Taylor_plus_signed=positive, Taylor_minus_signed=negative,
                Taylor_plus_abs=abs(positive), Taylor_minus_abs=abs(negative),
                Taylor_plus_over_h2=positive/h**2, Taylor_minus_over_h2=negative/h**2,
                Taylor_cancellation_floor=floor, centered_cancellation_floor=floor/h)

def quadratic_windows(rows, order_interval=(1.8, 2.2)):
    """Return every eligible 3-scale window; no best scale is selected."""
    intervals = []
    for left, right in zip(rows, rows[1:]):
        item = dict(h_left=left['h'], h_right=right['h'], eligible=False)
        if left.get('metrics') is not None and right.get('metrics') is not None:
            lm, rm = left['metrics'], right['metrics']
            good = True
            for sign in ('plus', 'minus'):
                a, b = lm['Taylor_'+sign+'_abs'], rm['Taylor_'+sign+'_abs']
                above = a > lm['Taylor_cancellation_floor'] and b > rm['Taylor_cancellation_floor']
                order = math.log(a/b)/math.log(left['h']/right['h']) if a > 0 and b > 0 else None
                item[sign+'_order'] = order
                item[sign+'_above_floor'] = above
                good = good and above and order is not None and order_interval[0] <= order <= order_interval[1]
            item['eligible'] = bool(good)
        intervals.append(item)
    windows = []
    for i in range(len(intervals)-1):
        if intervals[i]['eligible'] and intervals[i+1]['eligible']:
            windows.append(dict(indices=[i, i+1, i+2], h=[rows[k]['h'] for k in (i, i+1, i+2)]))
    return intervals, windows
