#!/bin/bash
case " \ in
 status|ps) exec /data/HyperQwen/start.sh status ;;
 *) exec /data/HyperQwen/start.sh up \\ ;;
esac
