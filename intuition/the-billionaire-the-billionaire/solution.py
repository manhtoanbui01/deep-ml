def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    num_people = len(salaries)
    sorted_salaries = sorted(salaries)
    if num_people % 2 == 1:
        return sorted_salaries[num_people // 2]
    else:
        return 0.5 * (sorted_salaries[num_people // 2 - 1] + sorted_salaries[num_people // 2])
