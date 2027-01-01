"""§58 nested the software package inside the development archive. Resolve that actual location only."""
import c3, runpy,sys
c3.PK=c3.A/'pkg_hpolish_rna';c3.M=c3.PK/'hpolish_rna'
c3.check(c3.PK/'SHA256SUMS','b4ee718a02dc7bb677c6bbb5479a36952b4ba9304fe321cb803ec83c7926d82e')
c3.check(c3.A/'SHA256SUMS','9b18f69aa29a5d18fff2652d93153e5dc784be593e625afcca755aad2e5c3795')
if __name__=='__main__':
    import freeze59,blind59
    if not (c3.D/'locked.json').exists():freeze59.lock()
    if not (c3.D/'blinded.json').exists():blind59.main('first')
    if not (c3.D/'repeat.json').exists():blind59.main('repeat')
