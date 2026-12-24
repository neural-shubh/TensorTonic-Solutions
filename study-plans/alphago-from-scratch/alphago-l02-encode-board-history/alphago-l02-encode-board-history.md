# Encode AlphaGo Zero Board History

A single board shows where the stones are, but it can hide a recent capture or a sequence of passes. History planes give the network a short record of play while keeping the same board coordinate aligned across time.

## The viewpoint stays fixed

Each position contributes two binary grids. The first marks stones belonging to the player about to move **now**. The second marks their opponent. An empty point is zero in both grids.

Suppose White is about to play and a Black stone at $(1,2)$ survived the last two turns. In all three available positions that point contributes the pair $(0,1)$. The player who moved in an older position has no effect on the ordering of this pair.

## The channel order carries time

The newest pair comes first. Keeping eight pairs gives every sample the same space for recent events. If just three boards exist, they occupy six planes and ten unused history planes stay zero. Repeating the earliest board would invent observations.

The last grid identifies the absolute colour of the current player. It is filled with ones for Black and zeros for White. This distinguishes two positions that look identical in relative colours but differ in whose turn it is, which matters when White receives komi.

## Common mistakes to avoid

- **Alternating perspectives.** A stationary stone would appear to change sides.
- **Grouping planes by colour.** A network expecting adjacent time pairs would read the wrong frame.
- **Padding with copies.** Earlier stones would appear to have survived longer than observed.
- **Omitting the colour grid.** Relative stone ownership alone cannot identify Black.