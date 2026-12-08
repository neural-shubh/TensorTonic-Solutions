def baseline_predict(ratings_matrix, target_pairs):
  total = sum(sum(row) for row in ratings_matrix)
  elements = sum(
      1
      for row in ratings_matrix
      for rating in row
      if rating != 0
  )

  global_avg = total / elements

  user_bias = []
  for user in ratings_matrix:
    user_ratings = [rating for rating in user if rating != 0]
    if user_ratings:
      user_avg = sum(user_ratings) / len(user_ratings)
      biases = user_avg - global_avg
    else:
      biases = 0
    user_bias.append(biases)

  item_bias = []
  for item in zip(*ratings_matrix):
    item_ratings = [rating for rating in item if rating != 0]
    if item_ratings:
      item_avg = sum(item_ratings) / len(item_ratings)
      biases = item_avg - global_avg
    else:
      biases = 0 
    item_bias.append(biases)

  prediction  = []
  for user_idx, item_idx in target_pairs:
    pred = global_avg + user_bias[user_idx] + item_bias[item_idx]
    prediction.append(pred)

  return prediction