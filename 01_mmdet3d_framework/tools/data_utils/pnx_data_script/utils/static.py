def get_sort_category_counter(category_counter):
    sort_category =  sorted(category_counter.items(), key= lambda d:d[1], reverse=True)
    filter_category = {}
    for items in sort_category:
        if items[1] == 0:
            continue
        filter_category[items[0]] = items[1]
    return filter_category