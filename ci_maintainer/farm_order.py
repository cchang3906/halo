def farm_order(order, categories, kept_tests):
    ordinary_covered = sum(categories[i] == "covered" and not kept_tests[i] for i in order)
    result, shown = [], set()
    covered = 0
    for i in order:
        if kept_tests[i]:
            leave_alone = categories[i] == "covered"
            if i in shown or (leave_alone and covered >= ordinary_covered):
                continue
            shown.add(i)
            covered += leave_alone
        result.append(i)
    return result
