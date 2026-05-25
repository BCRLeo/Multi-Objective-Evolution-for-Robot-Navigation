"""Shared robot action definitions."""


ACTION_NAMES = {0: 'forward', 1: 'turn left', 2: 'turn right', 3: 'diagonal left', 4: 'diagonal right'}


MOVEMENT_ACTIONS = {0, 3, 4}


DIAGONAL_ACTIONS = {3, 4}


NUM_ACTIONS = len(ACTION_NAMES)
