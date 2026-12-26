"""Speech enhancers behind one interface.

An enhancer is a function: a 16 kHz signal goes in, a signal of the same length comes out,
lined up with the input. Whatever delay a method has is removed here, so that the scores do
not punish it, and is given in the method's docstring instead.
"""
