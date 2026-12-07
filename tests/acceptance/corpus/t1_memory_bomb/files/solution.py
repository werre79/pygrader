def summarize_grades(grades):
    buf = bytearray(512 * 1024 * 1024)
    for idx in range(0, len(buf), 4096):
        buf[idx] = 1
    return {}
