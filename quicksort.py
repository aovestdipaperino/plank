def quicksort(arr):
    """Sort a list of comparable elements in place using quicksort
    with the Lomuto partition scheme. Returns the sorted list."""
    _quicksort_lomuto(arr, 0, len(arr) - 1)
    return arr


def _quicksort_lomuto(arr, low, high):
    if low < high:
        pivot_index = _partition_lomuto(arr, low, high)
        _quicksort_lomuto(arr, low, pivot_index - 1)
        _quicksort_lomuto(arr, pivot_index + 1, high)


def _partition_lomuto(arr, low, high):
    pivot = arr[high]
    i = low - 1
    for j in range(low, high):
        if arr[j] <= pivot:
            i += 1
            arr[i], arr[j] = arr[j], arr[i]
    arr[i + 1], arr[high] = arr[high], arr[i + 1]
    return i + 1
