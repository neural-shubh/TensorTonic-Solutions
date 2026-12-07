
import math
import numpy as np

def roi_pool(feature_map, rois, output_size):
  feature_map = np.asarray(feature_map)
  cnn_object = feature_map.shape
  output_h = output_w = output_size
  results = []

  for roi in rois:
    x1, y1, x2, y2 = roi

    roi_h = max(y2 - y1, 1)
    roi_w = max(x2 - x1, 1)

    bin_h = roi_h / output_h
    bin_w = roi_w / output_w
    pooled = np.zeros((output_h, output_w))

    for i in range(output_h):
      for j in range(output_w):

        h_start = y1 + math.floor(i * bin_h)
        h_end = y1 + math.floor((i + 1) * bin_h)
        w_start = x1 + math.floor(j * bin_w)
        w_end = x1 + math.floor((j + 1) * bin_w)

        h_start = max(h_start, y1)
        h_end = max(h_end, h_start + 1)
        w_start = max(w_start, x1)
        w_end = max(w_end, w_start + 1)

        region = feature_map[h_start:h_end, w_start:w_end]

        if region.size == 0:
          max_value = 0
        else:
          max_value = np.max(region)

        pooled[i][j] = max_value

    results.append(pooled.tolist())

  return results
