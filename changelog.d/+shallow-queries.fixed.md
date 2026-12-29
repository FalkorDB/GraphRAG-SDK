**`update()` and small writes are much faster on FalkorDB 4.x.** Each update
spent over a second while the server parsed a few deeply nested queries, 0.7 s
of it in a cleanup query added in 1.10.0. FalkorDB 4.x takes about twice as
long for every level of nesting, and by default keeps too few parsed queries
to reuse them between updates. The queries are now shallow and store the same
results: in a small test an update went from 1.6 s to 0.15 s. FalkorDB 6 was
not affected.
