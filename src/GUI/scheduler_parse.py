#!/usr/bin/env python3
# encoding: utf-8

"""
    Generic parsing helpers for the test queue (pending/executing/finished),
    shared by the GUI scheduler tab and terminal tools (check_test_queue.py).
    Kept free of PyQt6 so it imports on headless machines (5080 workers) that
    do not have the Qt GUI dependencies installed. Split out of GUI.scheduler_tab.
"""

from utils import parseYaml, log, bcolors
from argument_parser import configArgParser


"""
    Gets dict with options from argparse
"""
def getArgParseOptions(argparse = configArgParser()):
    options = {}
    for action in argparse._actions:
            if action.option_strings and len(action.option_strings) > 1:
                long_option = str(action.option_strings[1]).replace("--","").title()
                if long_option != "Help":
                    choices = action.choices  # Obtener las opciones 'choices' del objeto 'action'
                    # Convertir las opciones a una lista si es un conjunto o un diccionario
                    if isinstance(choices, (set, dict)):
                        choices = list(choices)
                    options[long_option] = {'title': long_option, 'long':action.option_strings[1], 'short':action.option_strings[0],
                                            'action': action, 'help': action.help, 'type': action.type, 'choices': choices,
                                            'nargs': action.nargs, 'default': action.default}
    return options

"""
    Gets list of lists (matrix) with the content of the given file processed. Data from
    file is displayed and the rest is filled with arg_options defaults.
    Returns a binary mask with which data was configured
"""
def parseTestFile(yaml_path, arg_options = getArgParseOptions()):
    data = parseYaml(yaml_path)

    if not data:
        log(f"File seems to be empty, nothing to retrieve in {yaml_path}.", bcolors.WARNING)
        return None, None

    return parseDataMatrix(data, yaml_path)

def parseDataMatrix(data, yaml_path, arg_options = getArgParseOptions()):
    num_rows = len(data)
    num_cols = len(arg_options.keys())
    column_tiles = list(arg_options.keys())

    rows = [['' for _ in range(num_cols)] for _ in range(num_rows)]
    nondefault_mask = [[0 for _ in range(num_cols)] for _ in range(num_rows)]
    for row, test in enumerate(data):
        if not test:
            log(f"Test seems to be empty in {yaml_path}.", bcolors.WARNING)
            return None, None
        # for i, (command, content) in enumerate(zip(test[::2], test[1::2])):
        column_index = None
        for item in test:
            is_cmd = False
            for column_title, column_info in arg_options.items():
                # If item is command, store it. If not add contents to it
                if item == column_info['long'] or item == column_info['short']:
                    column_index = list(arg_options.keys()).index(column_title)
                    is_cmd = True
            if not is_cmd:
                if nondefault_mask[row][column_index] == 1:
                    # If theres an element already, turn to list
                    if not isinstance(rows[row][column_index], list):
                        rows[row][column_index] = [rows[row][column_index]]
                    rows[row][column_index].append(str(item))
                else:
                    # Si es el primer elemento, no lo conviertas en una lista
                    rows[row][column_index] = str(item)
                nondefault_mask[row][column_index] = 1

    # Fill empty cells with default
    for row_idx, row in enumerate(rows):
        for col_idx, data in enumerate(row):
            if data == "":
                column_title = column_tiles[col_idx]
                if column_title in arg_options:
                    default_value = arg_options[column_title]['action'].default
                    if default_value is not None:
                        rows[row_idx][col_idx] = str(default_value)

    rows.insert(0, column_tiles)
    nondefault_mask.insert(0, column_tiles)
    return rows, nondefault_mask
