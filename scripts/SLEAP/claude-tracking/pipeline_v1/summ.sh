for v in "$@"; do
 echo "######## $v"
 grep -h "score 0.8-1.1" log_fg_$v.txt | sed 's/fg pct.*//'
 grep -h "static debris\|id [01] frames" log_trk_$v.txt | cut -c1-150
 grep -h "rim-crawl\|larva [01]: model\|contact\|max step" log_p3_$v.txt | cut -c1-260
done
