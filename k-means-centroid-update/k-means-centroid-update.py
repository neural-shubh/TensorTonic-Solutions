def k_means_centroid_update(points, assignments, k):
  dimensions = len(points[0])
  centroid = [[0] * dimensions for _ in range(k)]
  count = [0] * k

  for point, cluster in zip(points, assignments): 
    count[cluster] += 1

    for d in range(dimensions):
      centroid[cluster][d] += point[d]

  for cluster in range(k):
    if count[cluster] > 0:

        for d in range(dimensions):
          centroid[cluster][d] /= count[cluster]
  
  return centroid