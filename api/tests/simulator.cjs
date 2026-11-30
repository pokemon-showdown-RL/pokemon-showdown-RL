// Test transport only. Showdown's own splitter enforces each player's view.
const path = require('node:path');
const readline = require('node:readline');
const {BattleStream, getPlayerStreams} = require(path.resolve(process.argv[2], 'dist/sim'));
const streams = getPlayerStreams(new BattleStream());
for (const side of ['p1', 'p2']) {
    (async () => {
        for await (const data of streams[side]) {
            process.stdout.write(JSON.stringify({side, data}) + '\n');
        }
    })().catch(error => { console.error(error); process.exitCode = 1; });
}
// Never serialize the omniscient or spectator streams into Python/model inputs.
readline.createInterface({input: process.stdin}).on('line', line => {
    const {side, choice} = JSON.parse(line);
    if (side !== 'p1' && side !== 'p2') throw new Error('Invalid player side');
    void streams[side].write(choice);
});
void streams.omniscient.write(
    '>start {"formatid":"gen9randombattle","seed":[42,7,19,99]}\n' +
    '>player p1 {"name":"TestA"}\n>player p2 {"name":"TestB"}'
);
