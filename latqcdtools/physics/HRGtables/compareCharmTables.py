#!/usr/bin/env python3
#
# compareCharmTables.py
#
# Compare the 2024 charm hadron tables (PDG-HRG2024c, QM-HRG2024c) against an older hadron table and report which
# open-charm states are new, which were updated, and which were dropped. Names are not consistent between tables,
# so states are matched by their quantum numbers (Q, B, S, C, g, w). Within a set of identical quantum numbers, old and
# new states are paired by closest mass, with no limit on the mass difference. A pair with identical masses counts as
# unchanged; any other pair counts as updated. Anything left over is new (in the 2024 table only) or dropped (in the
# old table only). Only open-charm states of the old table are used. Run with no arguments.
#
import os
import numpy as np
import latqcdtools.base.logger as logger
from latqcdtools.base.readWrite import readTable


HERE      = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, 'hadron_list_ext_strange_charm_2020.txt')


def readHadronTable(filename):
    """
    Read a hadron table and keep only open-charm states.

    Args:
        filename (str): path to a table with columns name, M, Q, B, S, C, g, w.

    Returns:
        list: one dictionary per charmed state.
    """
    names, M, Q, B, S, C, g, w = readTable(filename, usecols=(0,1,2,3,4,5,6,7),
                                           dtype="U32,f8,i8,i8,i8,i8,i8,i8")
    states = []
    for i in range(len(names)):
        if C[i] == 0:
            continue
        states.append({'name': names[i], 'M': M[i], 'QN': (Q[i], B[i], S[i], C[i], g[i], w[i])})
    return states


def pairDistance(pair):
    """
    Mass difference of an (old index, new index, |dM|) triple, used for sorting.
    """
    return pair[2]


def compareTables(oldStates, newStates):
    """
    Match new states to old ones by quantum numbers and closest mass.

    Args:
        oldStates (list): states from the reference table.
        newStates (list): states from the 2024 table.

    Returns:
        tuple: lists of unchanged pairs, updated pairs, new states, dropped states.
    """
    candidates = []
    for i in range(len(oldStates)):
        for j in range(len(newStates)):
            if oldStates[i]['QN'] != newStates[j]['QN']:
                continue
            dM = abs(oldStates[i]['M'] - newStates[j]['M'])
            candidates.append((i, j, dM))
    candidates.sort(key=pairDistance)

    usedOld   = set()
    usedNew   = set()
    unchanged = []
    updated   = []
    for i, j, dM in candidates:
        if i in usedOld or j in usedNew:
            continue
        usedOld.add(i)
        usedNew.add(j)
        if dM == 0:
            unchanged.append((oldStates[i], newStates[j]))
        else:
            updated.append((oldStates[i], newStates[j]))

    new     = []
    dropped = []
    for j in range(len(newStates)):
        if j not in usedNew:
            new.append(newStates[j])
    for i in range(len(oldStates)):
        if i not in usedOld:
            dropped.append(oldStates[i])
    return unchanged, updated, new, dropped


def formatQN(QN):
    """
    Format quantum numbers as a string.
    """
    return 'Q=%2d B=%2d S=%2d C=%2d g=%2d w=%2d' % QN


def report(newFile, oldFile):
    """
    Compare one 2024 table against a reference table and print the result.

    Args:
        newFile (str): path to the 2024 charm table.
        oldFile (str): path to the reference table.

    Returns:
        list: counts of unchanged, updated, new and dropped states.
    """
    oldStates = readHadronTable(oldFile)
    newStates = readHadronTable(newFile)
    unchanged, updated, new, dropped = compareTables(oldStates, newStates)

    logger.info()
    logger.info('=' * 100)
    logger.info(os.path.basename(newFile), '(', len(newStates), 'charm states ) vs', os.path.basename(oldFile),
                '(', len(oldStates), 'charm states )')
    logger.info('unchanged:', len(unchanged), ' updated:', len(updated), ' new:', len(new), ' dropped:', len(dropped))
    logger.info('=' * 100)

    logger.info()
    logger.info('UPDATED (old name -> new name, old M -> new M [MeV]):')
    for old, nu in updated:
        logger.info('  %-14s -> %-14s %9.2f -> %9.2f  (%+8.2f)  %s'
                    % (old['name'], nu['name'], old['M'], nu['M'], nu['M'] - old['M'], formatQN(nu['QN'])))

    logger.info()
    logger.info('NEW (only in', os.path.basename(newFile) + '):')
    for nu in new:
        logger.info('  %-14s %9.2f  %s' % (nu['name'], nu['M'], formatQN(nu['QN'])))

    logger.info()
    logger.info('DROPPED (only in', os.path.basename(oldFile) + '):')
    for old in dropped:
        logger.info('  %-14s %9.2f  %s' % (old['name'], old['M'], formatQN(old['QN'])))

    return [len(unchanged), len(updated), len(new), len(dropped)]


PDGcounts = report(os.path.join(HERE, 'PDG-HRG2024c'), REFERENCE)
QMcounts  = report(os.path.join(HERE, 'QM-HRG2024c'), REFERENCE)

logger.info()
logger.info('=' * 100)
logger.info('SUMMARY: open-charm states compared with', os.path.basename(REFERENCE))
logger.info('%-14s %10s %10s %10s %10s' % ('table', 'unchanged', 'updated', 'new', 'dropped'))
logger.info('%-14s %10d %10d %10d %10d' % tuple(['PDG-HRG2024c'] + PDGcounts))
logger.info('%-14s %10d %10d %10d %10d' % tuple(['QM-HRG2024c'] + QMcounts))
logger.info('=' * 100)
