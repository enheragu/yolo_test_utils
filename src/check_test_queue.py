#!/usr/bin/env python3
# encoding: utf-8

"""
    Prints in terminal the different files (pending, executing...) in tables
"""
import os
import re
import sys
import glob
import shutil
from collections import Counter, OrderedDict
import tabulate as tabulate_module
from tabulate import tabulate

from utils import log, bcolors, logTable
from GUI.scheduler_parse import parseTestFile, parseDataMatrix
from utils.yaml_utils import parseYaml
from test_scheduler import pending_file_default, pending_stopped_default, executing_file_default, finished_file_ok_default, finished_file_failed_default

# Trained model under runs/detect: root and /weights/best.pt are printed once in the legend
runs_model_re = re.compile(r'^(.*/runs/detect)/(.+)/weights/best\.pt$')
path_columns = ('Model', 'Path-Name')
# tabulate adds 2 extra spaces to every header-sized column on top of the cell padding; headers are kept as they are
tabulate_module.MIN_PADDING = 0


def filterOutputMatrix(matrix, black_list=['Pretrained', 'Test-Name', 'Dataset', 'Deterministic', 'Run-Mode', 'Batch']):
    header = matrix[0]
    indexes = [i for i, title in enumerate(header) if title not in black_list]
    filtered_mat = [[row[i] for i in indexes] for row in matrix]
    return filtered_mat

def compactMatrix(matrix):
    """
        Shortens Model and Path-Name for terminal display without losing information:
        - Model: runs/detect root and /weights/best.pt are removed (root printed in the legend). Only when all
          best.pt models share the same root; other models (yaml for trainings) are kept as they are.
        - Path-Name: when it starts with the Model run dir, that part is shown as '…'.
        Returns the new matrix, the Model run dir of each row (None if not a best.pt) and the legend lines.
    """
    header = matrix[0]
    rows = [list(row) for row in matrix[1:]]
    run_dirs = [None] * len(rows)
    legend = []

    if 'Model' in header:
        mi = header.index('Model')
        matches = [runs_model_re.match(row[mi]) if isinstance(row[mi], str) else None for row in rows]
        roots = {match.group(1) for match in matches if match}
        if len(roots) == 1:  # Several roots (models from different machines) -> keep full paths
            legend.append(f"Model = {roots.pop()}/<run dir>/weights/best.pt")
            for idx, match in enumerate(matches):
                if match:
                    run_dirs[idx] = match.group(2)
                    rows[idx][mi] = match.group(2)

    if 'Path-Name' in header:
        pi = header.index('Path-Name')
        n_short = 0
        for idx, row in enumerate(rows):
            if run_dirs[idx] and isinstance(row[pi], str) and row[pi].startswith(run_dirs[idx] + '/'):
                row[pi] = '…/' + row[pi][len(run_dirs[idx]) + 1:]
                n_short += 1
        if n_short:
            legend.append(f"Path-Name '…/x' = <Model run dir>/x ({n_short} of {len(rows)} rows; other values are shown in full)")

    return [header] + rows, run_dirs, legend

def splitPath(value, level):
    """ Splits a path in lines at '/' (folder names are never cut). Level 1: last folder in its own line;
        level 2: one folder per line """
    if level == 0 or not isinstance(value, str) or '/' not in value:
        return value
    if level == 1:
        head, tail = value.rsplit('/', 1)
        return f"{head}/\n{tail}"
    return '/\n'.join(value.split('/'))

def splitColumn(values, level):
    """ Splits only the cells longer than the column width that the split level gives, so short values
        (as '…/mono_lwir') stay in one line """
    width = max(len(line) for value in values for line in str(splitPath(value, level)).split('\n'))
    return [splitPath(value, level) if len(str(value)) > width else value for value in values]

def renderTable(matrix, nondefault, level=0):
    rows = [list(row) for row in matrix[1:]]
    if level:
        for title in path_columns:
            if title in matrix[0]:
                col = matrix[0].index(title)
                for row, value in zip(rows, splitColumn([row[col] for row in rows], level)):
                    row[col] = value
    table = [matrix[0]]
    for row, mask_row in zip(rows, nondefault[1:]):
        # Color each line on its own so multi-line cells do not spill the color over the borders
        table.append(['\n'.join(f"{bcolors.OKGREEN}{line}{bcolors.ENDC}" for line in str(value).split('\n')) if mask == 1 else value
                      for value, mask in zip(row, mask_row)])
    return tabulate(table, headers="firstrow", colalign=("center",), numalign="center", tablefmt='fancy_grid', showindex=True)

def terminalWidth():
    """ Terminal columns; None when output is not a terminal (piped or redirected), so tables are not wrapped """
    if not sys.stdout.isatty():
        return None
    return shutil.get_terminal_size().columns

def fitTable(matrix, nondefault):
    """ Renders the table; if it is wider than the terminal, path columns are split in lines at '/' (lowest level
        that fits; if none fits, the narrowest one with fewer lines) """
    max_width = terminalWidth()
    best_width, best_table = None, None
    for level in (0, 1, 2):
        formatted_table = renderTable(matrix, nondefault, level)
        width = len(formatted_table.splitlines()[1])
        if best_width is None or width < best_width:
            best_width, best_table = width, formatted_table
        if max_width is None or width <= max_width:
            break
    return best_table

def summaryTable(matrix, run_dirs):
    """ Number of entries per model group (<eq>/<group>, or Path-Name for trainings) and Result-Tag, in queue order """
    header = matrix[0]
    ti = header.index('Result-Tag') if 'Result-Tag' in header else None
    pi = header.index('Path-Name') if 'Path-Name' in header else None
    counts = OrderedDict()
    tags = []
    for row, run_dir in zip(matrix[1:], run_dirs):
        group = os.path.dirname(run_dir) if run_dir else (str(row[pi]) if pi is not None else '-')
        tag = str(row[ti]) if ti is not None and row[ti] else '-'
        if tag not in tags:
            tags.append(tag)
        counts.setdefault(group, Counter())[tag] += 1

    table = [[group] + [count.get(tag, '') for tag in tags] + [sum(count.values())] for group, count in counts.items()]
    return tabulate(table, headers=['Model group'] + tags + ['Total'], colalign=['left'] + ['center'] * (len(tags) + 1), tablefmt='fancy_outline')

def printColoredTable(file, title_in):
    if not os.path.exists(file):
        log(f"File not found, table wont be displayed: {file}", bcolors.ERROR)
        return

    print("\n")
    log(f"Get test queue from {file}")

    title = f"  {title_in}  "
    data = parseYaml(file)
    if isinstance(data, list):
        matrix, nondefault = parseDataMatrix(data, file)
        # matrix, nondefault = parseTestFile(file)
    elif isinstance(data, dict):
        if not data.get('test'):  # idle scheduler: executing yaml is {}
            log(f"Nothing executing in {file}.")
            return
        matrix, nondefault = parseDataMatrix([data['test']], file)
    else:
        log(f"Data is not of a handled type: {type(data)}", bcolors.ERROR)
        return

    if not matrix:
        log(f"Empty matrix, no table to display from {file}.", bcolors.ERROR)
        return
    if len(matrix) == 1:  # Only the header: empty queue (pending yaml is [])
        log(f"No tests in {file}.")
        return

    matrix = filterOutputMatrix(matrix)
    nondefault = filterOutputMatrix(nondefault)
    display_matrix, run_dirs, legend = compactMatrix(matrix)
    formatted_table = fitTable(display_matrix, nondefault)

    table_width = len(formatted_table.splitlines()[1]) # Get length from header row, which is second one
    title_dashes = '-' * ((table_width - len(title)) // 2)

    print(f"{bcolors.OKCYAN}{title_dashes}{title}{title_dashes}{bcolors.ENDC}\n")
    for line in formatted_table.splitlines():
        print(line)
    # Legend below the table so it is at hand after long tables
    for line in legend:
        print(f"  {line}")
    # Count of entries per model group and Result-Tag (disabled, kept in case it is useful)
    # if len(display_matrix) > 2:
    #     print(f"\n{bcolors.OKCYAN}  Entries per model group and Result-Tag (queue order)  {bcolors.ENDC}")
    #     print(summaryTable(display_matrix, run_dirs))
    print("\n\n")

    # Exported files keep the full table (paths not shortened, no color codes)
    cache_path = f"{os.getenv('HOME')}/.cache/eeha_yolo_test"
    logTable(row_data=matrix, output_path=cache_path, filename=f"{title_in.lower().replace(' ','_')}", screen=False, showindex=True)

if __name__ == "__main__":
    printColoredTable(pending_file_default, "Pending Test table")

    def iterate_executing(patron):
        # Iterar sobre los archivos que coinciden con el patrón
        for archivo in glob.glob(patron):
            yield archivo

    executing_file_template = executing_file_default.replace(".yaml", "*.yaml")
    for executing in iterate_executing(executing_file_template):
        printColoredTable(executing, "Executing Test table")
